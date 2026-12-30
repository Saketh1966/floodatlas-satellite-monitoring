"""Download bounded event-grouped hand-labeled Sen1Floods11 subset from public GCS bucket."""

from __future__ import annotations

import concurrent.futures
import json
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _collect_event_chips(raw_dir: Path) -> dict[str, list[str]]:
    by_event: dict[str, list[str]] = {}
    for fname in ("flood_train_data.csv", "flood_valid_data.csv", "flood_test_data.csv", "flood_bolivia_data.csv"):
        for line in (raw_dir / fname).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            s1_name = line.split(",")[0].strip()
            chip_prefix = s1_name.replace("_S1Hand.tif", "")
            ev = chip_prefix.split("_")[0]
            by_event.setdefault(ev, [])
            if chip_prefix not in by_event[ev]:
                by_event[ev].append(chip_prefix)
    for ev in by_event:
        by_event[ev].sort()
    return by_event


def _download_one(args: tuple[str, Path]) -> tuple[str, int]:
    url, dst = args
    if dst.exists() and dst.stat().st_size > 0:
        return dst.name, dst.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dst)
    return dst.name, dst.stat().st_size


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    raw_dir = ROOT / "data" / "raw"
    by_event = _collect_event_chips(raw_dir)
    base_url = cfg["dataset"]["bucket_base_url"]

    manifest: list[dict[str, str]] = []
    tasks: list[tuple[str, Path]] = []
    for split_name, ev_map_key in (
        ("train", "train_events"),
        ("validation", "validation_events"),
        ("test", "test_events"),
    ):
        for ev, limit in cfg["subset"][ev_map_key].items():
            selected = by_event[ev][:limit]
            for chip in selected:
                manifest.append({"chip_id": chip, "event": ev, "split": split_name})
                for layer, folder in (
                    ("S1Hand", "S1Hand"),
                    ("LabelHand", "LabelHand"),
                    ("JRCWaterHand", "JRCWaterHand"),
                ):
                    fname = f"{chip}_{layer}.tif"
                    url = f"{base_url}/data/flood_events/HandLabeled/{folder}/{fname}"
                    dst = raw_dir / "chips" / folder / fname
                    tasks.append((url, dst))

    (raw_dir / "subset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Downloading {len(tasks)} GeoTIFF files across {len(manifest)} chips...")
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for i, (_, size) in enumerate(pool.map(_download_one, tasks), 1):
            total_bytes += size
            if i % 60 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} files ({total_bytes / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
