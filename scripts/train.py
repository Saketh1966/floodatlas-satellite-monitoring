"""Train S1 threshold baseline, Compact U-Net, and DeepLabV3 on event-grouped splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.floodatlas.config import load_config
from source.floodatlas.models import train_flood_models
from source.floodatlas.storage import FloodStorage


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FloodAtlas segmentation models")
    parser.add_argument("--db", default=str(ROOT / "data" / "floodatlas.db"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    args = parser.parse_args()

    cfg = load_config()
    storage = FloodStorage(args.db)
    train_chips = storage.list_chips("train")
    val_chips = storage.list_chips("validation")

    print(f"Training on {len(train_chips)} chips, validating on {len(val_chips)} chips...")
    bundle = train_flood_models(train_chips, val_chips, cfg)
    out = bundle.save(args.checkpoint_dir)
    print(f"Saved model bundle to {out}")
    print(json.dumps({
        "train_tiles_256": bundle.metadata["train_tiles_256"],
        "val_tiles_256": bundle.metadata["val_tiles_256"],
        "s1_threshold": bundle.metadata["s1_threshold"],
        "unet_train_s": bundle.metadata["unet"]["train_seconds"],
        "unet_val_iou": bundle.metadata["unet"]["best_val_iou"],
        "deeplab_train_s": bundle.metadata["deeplab"]["train_seconds"],
        "deeplab_val_iou": bundle.metadata["deeplab"]["best_val_iou"],
    }, indent=2))


if __name__ == "__main__":
    main()
