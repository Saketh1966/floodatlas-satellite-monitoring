"""Ingest bounded Sen1Floods11 GeoTIFF triplets, verify spatial/event isolation, and emit data_card.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.floodatlas.config import load_config
from source.floodatlas.ingest import ingest_subset, write_data_card
from source.floodatlas.storage import FloodStorage


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and validate Sen1Floods11 GeoTIFF subset")
    parser.add_argument("--manifest", default=str(ROOT / "data" / "raw" / "subset_manifest.json"))
    parser.add_argument("--chips-dir", default=str(ROOT / "data" / "raw" / "chips"))
    parser.add_argument("--db", default=str(ROOT / "data" / "floodatlas.db"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cfg = load_config()
    storage = FloodStorage(args.db)
    audit = ingest_subset(args.manifest, args.chips_dir, cfg, storage=storage)
    rep_dir = Path(args.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "ingest_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    card = write_data_card(audit, cfg, rep_dir / "data_card.md")
    print(f"Ingested {audit['valid_chip_count']}/{audit['manifest_count']} chips (skipped={len(audit['skipped_chips'])})")
    print(f"Leakage checks: {audit['leakage_checks']}")
    print(f"Data card written: {card}")


if __name__ == "__main__":
    main()
