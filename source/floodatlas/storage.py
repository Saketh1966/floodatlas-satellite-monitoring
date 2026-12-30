"""SQLite persistence for chip provenance, quality audit, review queue, and inference logs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class FloodStorage:
    """SQLite repository for GeoTIFF chip provenance, review queue, and audit logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chips (
                    chip_id TEXT PRIMARY KEY,
                    event TEXT NOT NULL,
                    split TEXT NOT NULL,
                    crs TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    bounds_json TEXT NOT NULL,
                    valid_pixel_ratio REAL NOT NULL,
                    flood_pixel_ratio REAL NOT NULL,
                    jrc_perm_water_ratio REAL NOT NULL,
                    true_flood_area_km2 REAL NOT NULL,
                    total_valid_area_km2 REAL NOT NULL,
                    s1_path TEXT NOT NULL,
                    label_path TEXT NOT NULL,
                    jrc_path TEXT NOT NULL,
                    s1_sha256 TEXT NOT NULL,
                    label_sha256 TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reviewer TEXT,
                    review_note TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_audit (
                    audit_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    chip_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_chips(self, rows: list[dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO chips (
                        chip_id, event, split, crs, width, height, bounds_json,
                        valid_pixel_ratio, flood_pixel_ratio, jrc_perm_water_ratio,
                        true_flood_area_km2, total_valid_area_km2,
                        s1_path, label_path, jrc_path, s1_sha256, label_sha256,
                        review_status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    ON CONFLICT(chip_id) DO UPDATE SET
                        event=excluded.event,
                        split=excluded.split,
                        crs=excluded.crs,
                        bounds_json=excluded.bounds_json,
                        valid_pixel_ratio=excluded.valid_pixel_ratio,
                        flood_pixel_ratio=excluded.flood_pixel_ratio,
                        jrc_perm_water_ratio=excluded.jrc_perm_water_ratio,
                        true_flood_area_km2=excluded.true_flood_area_km2,
                        total_valid_area_km2=excluded.total_valid_area_km2,
                        s1_path=excluded.s1_path,
                        label_path=excluded.label_path,
                        jrc_path=excluded.jrc_path,
                        s1_sha256=excluded.s1_sha256,
                        label_sha256=excluded.label_sha256,
                        updated_at=excluded.updated_at
                    """,
                    (
                        r["chip_id"],
                        r["event"],
                        r["split"],
                        r["crs"],
                        r["width"],
                        r["height"],
                        json.dumps(r["bounds_wgs84"]),
                        r["valid_pixel_ratio"],
                        r["flood_pixel_ratio"],
                        r["jrc_perm_water_ratio"],
                        r["true_flood_area_km2"],
                        r["total_valid_area_km2"],
                        r["s1_path"],
                        r["label_path"],
                        r["jrc_path"],
                        r["s1_sha256"],
                        r["label_sha256"],
                        now,
                    ),
                )

    def list_chips(self, split: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if split:
                rows = conn.execute("SELECT * FROM chips WHERE split = ? ORDER BY event, chip_id", (split,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chips ORDER BY split, event, chip_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["bounds_wgs84"] = json.loads(d.pop("bounds_json"))
            out.append(d)
        return out

    def get_chip(self, chip_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM chips WHERE chip_id = ?", (chip_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["bounds_wgs84"] = json.loads(d.pop("bounds_json"))
        return d

    def review_chip(
        self,
        chip_id: str,
        status: str,
        reviewer: str,
        note: str,
        idempotency_key: str | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM chips WHERE chip_id = ?", (chip_id,)).fetchone()
            if not existing:
                return None, False
            if idempotency_key:
                dup = conn.execute(
                    "SELECT * FROM review_audit WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if dup:
                    d = dict(existing)
                    d["bounds_wgs84"] = json.loads(d.pop("bounds_json"))
                    return d, False

            conn.execute(
                "UPDATE chips SET review_status = ?, reviewer = ?, review_note = ?, updated_at = ? WHERE chip_id = ?",
                (status, reviewer, note, now, chip_id),
            )
            conn.execute(
                """
                INSERT INTO review_audit (audit_id, idempotency_key, chip_id, status, reviewer, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (f"aud-{uuid.uuid4().hex[:10]}", idempotency_key, chip_id, status, reviewer, note, now),
            )
        return self.get_chip(chip_id), True
