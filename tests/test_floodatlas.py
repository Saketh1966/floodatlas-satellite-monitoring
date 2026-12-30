"""Unit, geospatial coordinate/projection, mask leakage, empty tile, and API tests for FloodAtlas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_bounds

from source.floodatlas.api import create_app
from source.floodatlas.config import load_config
from source.floodatlas.evaluate import polygonize_flood_mask
from source.floodatlas.ingest import (
    check_spatial_and_event_leakage,
    compute_equal_area_km2,
    ingest_subset,
    inspect_chip_triplet,
)
from source.floodatlas.models import S1ChannelScaler, train_flood_models
from source.floodatlas.storage import FloodStorage


def _write_dummy_chip(
    root: Path,
    chip_id: str,
    bounds: tuple[float, float, float, float],
    size: int = 64,
    flood_box: tuple[int, int, int, int] = (16, 16, 48, 48),
    nodata_band: bool = False,
) -> tuple[Path, Path, Path]:
    transform = from_bounds(*bounds, size, size)
    rng = np.random.default_rng(abs(hash(chip_id)) % 10_000)

    s1 = np.zeros((2, size, size), dtype=np.float32)
    s1[0] = rng.normal(-10.0, 1.5, size=(size, size))
    s1[1] = rng.normal(-16.0, 1.5, size=(size, size))

    lbl = np.zeros((size, size), dtype=np.int16)
    r0, c0, r1, c1 = flood_box
    lbl[r0:r1, c0:c1] = 1
    s1[0, r0:r1, c0:c1] = -18.0
    s1[1, r0:r1, c0:c1] = -25.0

    if nodata_band:
        lbl[:8, :] = -1
        s1[:, :4, :] = np.nan

    jrc = np.zeros((size, size), dtype=np.int16)
    jrc[0:10, 0:10] = 1

    for folder in ("S1Hand", "LabelHand", "JRCWaterHand"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    s1_p = root / "S1Hand" / f"{chip_id}_S1Hand.tif"
    lbl_p = root / "LabelHand" / f"{chip_id}_LabelHand.tif"
    jrc_p = root / "JRCWaterHand" / f"{chip_id}_JRCWaterHand.tif"

    with rasterio.open(s1_p, "w", driver="GTiff", height=size, width=size, count=2, dtype="float32", crs="EPSG:4326", transform=transform) as ds:
        ds.write(s1)
    with rasterio.open(lbl_p, "w", driver="GTiff", height=size, width=size, count=1, dtype="int16", crs="EPSG:4326", transform=transform) as ds:
        ds.write(lbl, 1)
    with rasterio.open(jrc_p, "w", driver="GTiff", height=size, width=size, count=1, dtype="int16", crs="EPSG:4326", transform=transform) as ds:
        ds.write(jrc, 1)
    return s1_p, lbl_p, jrc_p


def test_equal_area_projection_and_polygonize() -> None:
    # ~0.046 deg square near Bolivia (~5.1 km x 5.1 km = ~25-26 km^2)
    bounds = (-64.897, -13.614, -64.851, -13.568)
    area_km2 = compute_equal_area_km2(bounds, "EPSG:4326", "EPSG:6933")
    assert 20.0 < area_km2 < 32.0

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1  # exactly 25% of chip
    fc, poly_area = polygonize_flood_mask(mask, from_bounds(*bounds, 64, 64), "EPSG:4326", "chip1", "unet")
    assert len(fc["features"]) >= 1
    assert abs(poly_area - 0.25 * area_km2) < 0.5


def test_invalid_empty_tiles_and_overlap_leakage_rejected(tmp_path: Path) -> None:
    s1_p, lbl_p, jrc_p = _write_dummy_chip(tmp_path, "EvA_1", (0.0, 0.0, 0.05, 0.05), nodata_band=True)
    rec = inspect_chip_triplet("EvA_1", "EvA", "train", s1_p, lbl_p, jrc_p)
    assert rec["valid_pixel_ratio"] < 1.0

    # Empty file raises cleanly
    empty_s1 = tmp_path / "empty.tif"
    empty_s1.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        inspect_chip_triplet("Bad_1", "Bad", "train", empty_s1, lbl_p, jrc_p)

    # Spatial overlap across splits flagged
    overlap_records = [
        {"chip_id": "A_1", "event": "EvA", "split": "train", "bounds_wgs84": [0.0, 0.0, 0.1, 0.1]},
        {"chip_id": "B_1", "event": "EvB", "split": "test", "bounds_wgs84": [0.05, 0.05, 0.15, 0.15]},
    ]
    leak = check_spatial_and_event_leakage(overlap_records)
    assert leak["spatial_overlap_pairs"] == 1

    # S1ChannelScaler ignores NaN pixels cleanly
    scaler = S1ChannelScaler().fit([s1_p])
    assert np.all(np.isfinite(scaler.mean))
    assert np.all(np.isfinite(scaler.std))


def test_end_to_end_training_inference_geojson_and_review_api(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.training.tile_size = 32
    cfg.training.batch_size = 2
    cfg.training.unet_epochs = 2
    cfg.training.deeplab_epochs = 2

    chips_dir = tmp_path / "chips"
    manifest = []
    specs = [
        ("India_1", "India", "train", (75.0, 20.0, 75.04, 20.04)),
        ("India_2", "India", "train", (75.1, 20.0, 75.14, 20.04)),
        ("Pak_1", "Pakistan", "validation", (70.0, 28.0, 70.04, 28.04)),
        ("Bol_1", "Bolivia", "test", (-64.9, -13.6, -64.86, -13.56)),
    ]
    for cid, ev, sp, bnd in specs:
        _write_dummy_chip(chips_dir, cid, bnd, size=64, nodata_band=(cid == "Bol_1"))
        manifest.append({"chip_id": cid, "event": ev, "split": sp})

    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(manifest), encoding="utf-8")

    db_path = tmp_path / "flood.db"
    ckpt_dir = tmp_path / "ckpt"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    storage = FloodStorage(db_path)
    audit = ingest_subset(man_path, chips_dir, cfg, storage=storage)
    assert audit["valid_chip_count"] == 4
    assert audit["leakage_checks"]["spatial_overlap_pairs"] == 0

    bundle = train_flood_models(storage.list_chips("train"), storage.list_chips("validation"), cfg)
    bundle.save(ckpt_dir)

    app = create_app(db_path=db_path, checkpoint_dir=ckpt_dir, reports_dir=reports_dir, config=cfg)
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200

    inf = client.post("/api/chips/Bol_1/infer", json={"model_name": "unet"})
    assert inf.status_code == 200
    body = inf.json()
    assert body["chip_id"] == "Bol_1"
    assert "sar_composite" in body["overlays"]
    assert body["predicted_flood_area_km2"] >= 0.0

    gj = client.get("/api/chips/Bol_1/geojson?model_name=unet")
    assert gj.status_code == 200
    assert gj.json()["type"] == "FeatureCollection"

    # Idempotent chip review
    r1 = client.post("/api/chips/Bol_1/review", json={"status": "confirmed_flood", "reviewer": "qa", "note": "Ok", "idempotency_key": "k1"}).json()
    r2 = client.post("/api/chips/Bol_1/review", json={"status": "perm_water_artifact", "reviewer": "qa", "note": "Dup", "idempotency_key": "k1"}).json()
    assert r1["recorded"] is True
    assert r2["recorded"] is False
    assert r2["chip"]["review_status"] == "confirmed_flood"
