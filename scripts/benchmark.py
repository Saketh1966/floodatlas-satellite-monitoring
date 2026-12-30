"""Evaluate S1 threshold, Compact U-Net, and DeepLabV3 on event-held-out test chips."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.floodatlas.config import load_config
from source.floodatlas.evaluate import evaluate_heldout_events
from source.floodatlas.models import FloodModelBundle
from source.floodatlas.storage import FloodStorage


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FloodAtlas models on held-out Bolivia & Spain events")
    parser.add_argument("--db", default=str(ROOT / "data" / "floodatlas.db"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cfg = load_config()
    storage = FloodStorage(args.db)
    test_chips = storage.list_chips("test")
    bundle = FloodModelBundle.load(args.checkpoint_dir)
    summary = evaluate_heldout_events(bundle, test_chips, cfg, args.reports_dir)
    for name, m in summary["models"].items():
        print(
            f"  {name:14s} IoU={m['iou']:.4f} Dice={m['dice']:.4f} Prec={m['precision']:.4f} "
            f"Rec={m['recall']:.4f} PermWaterFP={m['perm_water_fp_rate']*100:.2f}% "
            f"AreaErr={m['mean_abs_area_error_km2_per_chip']:.3f}km2 p95={m['p95_latency_ms_per_chip']:.1f}ms"
        )


if __name__ == "__main__":
    main()
