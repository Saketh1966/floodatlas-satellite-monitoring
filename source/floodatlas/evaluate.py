"""Event-level evaluation, permanent-water FP audit, equal-area error, and GeoJSON vectorization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape

from source.floodatlas.config import FloodAtlasConfig
from source.floodatlas.ingest import compute_equal_area_km2
from source.floodatlas.models import FloodModelBundle


def polygonize_flood_mask(
    pred_mask: np.ndarray,
    transform: rasterio.Affine,
    src_crs: str,
    chip_id: str,
    model_name: str,
    equal_area_crs: str = "EPSG:6933",
) -> tuple[dict[str, Any], float]:
    """Polygonize predicted water mask into WGS84 GeoJSON and compute exact projected km^2 area."""
    mask_u8 = pred_mask.astype(np.uint8)
    feats = []
    geoms = []
    for geom_dict, val in shapes(mask_u8, mask=mask_u8 == 1, transform=transform):
        if int(val) == 1:
            poly = shape(geom_dict)
            if poly.is_valid and not poly.is_empty:
                geoms.append(poly)
                feats.append(poly)

    if not geoms:
        return {"type": "FeatureCollection", "features": []}, 0.0

    gdf = gpd.GeoDataFrame({"chip_id": [chip_id] * len(geoms), "model": [model_name] * len(geoms)}, geometry=geoms, crs=src_crs)
    areas_km2 = gdf.to_crs(equal_area_crs).area / 1_000_000.0
    gdf["area_km2"] = areas_km2.round(5)
    total_km2 = float(areas_km2.sum())
    if src_crs != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")
    return json.loads(gdf.to_json()), round(total_km2, 4)


def compute_entropy(probs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    ent = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return np.where(valid, ent, 0.0).astype(np.float32)


def evaluate_heldout_events(
    bundle: FloodModelBundle,
    test_chips: list[dict[str, Any]],
    config: FloodAtlasConfig,
    reports_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate S1 threshold baseline, Compact U-Net, and DeepLabV3 on identical held-out event chips."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models_to_eval = ("s1_threshold", "unet", "deeplab")
    results: dict[str, Any] = {}

    for model_name in models_to_eval:
        thr = bundle.get_threshold(model_name)
        agg = {
            "tp": 0, "fp": 0, "fn": 0, "tn": 0,
            "jrc_nonflood_total": 0, "jrc_nonflood_fp": 0,
            "jrc_overlap_with_pred": 0, "pred_total": 0,
            "abs_area_err_sum": 0.0, "true_area_sum": 0.0, "pred_area_sum": 0.0,
            "latencies_ms": [],
        }
        by_event: dict[str, dict[str, Any]] = {}

        for c in test_chips:
            ev = c["event"]
            eb = by_event.setdefault(
                ev,
                {
                    "chips": 0, "tp": 0, "fp": 0, "fn": 0,
                    "jrc_nonflood_total": 0, "jrc_nonflood_fp": 0,
                    "true_area_km2": 0.0, "pred_area_km2": 0.0, "abs_area_err_km2": 0.0,
                    "latencies_ms": [],
                },
            )
            with rasterio.open(c["s1_path"]) as s1_ds, rasterio.open(c["label_path"]) as lbl_ds, rasterio.open(c["jrc_path"]) as jrc_ds:
                s1 = s1_ds.read([1, 2])
                lbl = lbl_ds.read(1)
                jrc = jrc_ds.read(1)
                src_crs = str(s1_ds.crs or "EPSG:4326")
                bounds = tuple(float(v) for v in s1_ds.bounds)

            probs, valid_s1, inf_ms = bundle.predict_chip_probs(model_name, s1, tile_size=config.training.tile_size)
            valid = valid_s1 & (lbl != -1)
            pred = (probs >= thr) & valid
            truth = (lbl == 1) & valid
            perm = (jrc == 1) & valid

            tp = int(np.sum(pred & truth))
            fp = int(np.sum(pred & ~truth))
            fn = int(np.sum(~pred & truth))
            tn = int(np.sum(~pred & ~truth))

            # Permanent-water false positives: JRC marks permanent water, LabelHand marks non-water (0), yet predicted 1
            jrc_dry = perm & ~truth
            jrc_nonflood_tot = int(np.sum(jrc_dry))
            jrc_nonflood_fp = int(np.sum(pred & jrc_dry))
            jrc_overlap_pred = int(np.sum(pred & perm))

            chip_area_km2 = compute_equal_area_km2(bounds, src_crs, config.dataset.crs_equal_area)
            px_area = chip_area_km2 / max(lbl.size, 1)
            true_km2 = float(np.sum(truth)) * px_area
            pred_km2 = float(np.sum(pred)) * px_area
            abs_err = abs(pred_km2 - true_km2)

            agg["tp"] += tp
            agg["fp"] += fp
            agg["fn"] += fn
            agg["tn"] += tn
            agg["jrc_nonflood_total"] += jrc_nonflood_tot
            agg["jrc_nonflood_fp"] += jrc_nonflood_fp
            agg["jrc_overlap_with_pred"] += jrc_overlap_pred
            agg["pred_total"] += int(np.sum(pred))
            agg["true_area_sum"] += true_km2
            agg["pred_area_sum"] += pred_km2
            agg["abs_area_err_sum"] += abs_err
            agg["latencies_ms"].append(inf_ms)

            eb["chips"] += 1
            eb["tp"] += tp
            eb["fp"] += fp
            eb["fn"] += fn
            eb["jrc_nonflood_total"] += jrc_nonflood_tot
            eb["jrc_nonflood_fp"] += jrc_nonflood_fp
            eb["true_area_km2"] += true_km2
            eb["pred_area_km2"] += pred_km2
            eb["abs_area_err_km2"] += abs_err
            eb["latencies_ms"].append(inf_ms)

        def _metrics(d: dict[str, Any]) -> dict[str, Any]:
            tp, fp, fn = d["tp"], d["fp"], d["fn"]
            iou = tp / max(tp + fp + fn, 1)
            dice = (2 * tp) / max(2 * tp + fp + fn, 1)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            perm_fp = d["jrc_nonflood_fp"] / max(d["jrc_nonflood_total"], 1) if d["jrc_nonflood_total"] > 0 else 0.0
            return {
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "perm_water_fp_rate": round(perm_fp, 4),
                "jrc_nonflood_pixels": d["jrc_nonflood_total"],
                "jrc_nonflood_fp_pixels": d["jrc_nonflood_fp"],
            }

        event_summary = {}
        for ev, eb in sorted(by_event.items()):
            event_summary[ev] = {
                "chips": eb["chips"],
                **_metrics(eb),
                "true_area_km2": round(eb["true_area_km2"], 3),
                "pred_area_km2": round(eb["pred_area_km2"], 3),
                "mean_abs_area_error_km2": round(eb["abs_area_err_km2"] / max(eb["chips"], 1), 3),
                "mean_latency_ms_per_chip": round(float(np.mean(eb["latencies_ms"])), 2),
            }

        results[model_name] = {
            "model_name": model_name,
            "threshold": thr,
            "chips_evaluated": len(test_chips),
            **_metrics(agg),
            "total_true_area_km2": round(agg["true_area_sum"], 3),
            "total_pred_area_km2": round(agg["pred_area_sum"], 3),
            "mean_abs_area_error_km2_per_chip": round(agg["abs_area_err_sum"] / max(len(test_chips), 1), 3),
            "p50_latency_ms_per_chip": round(float(np.percentile(agg["latencies_ms"], 50)), 2),
            "p95_latency_ms_per_chip": round(float(np.percentile(agg["latencies_ms"], 95)), 2),
            "by_event": event_summary,
        }

    summary = {
        "project": "FloodAtlas",
        "subset_disclaimer": "Bounded event-held-out Sen1Floods11 subset; metrics apply strictly to Bolivia + Spain held-out events (N=30 chips), not full 446-chip benchmark.",
        "hardware_mode": "CPU",
        "training_metadata": bundle.metadata,
        "models": results,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m_rows = []
    ev_rows = []
    for name in models_to_eval:
        r = results[name]
        m_rows.append(
            f"| `{name}` | {r['iou']:.4f} | {r['dice']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['perm_water_fp_rate']*100:.2f}% | {r['mean_abs_area_error_km2_per_chip']:.3f} km^2 | "
            f"{r['p50_latency_ms_per_chip']:.1f} / {r['p95_latency_ms_per_chip']:.1f} ms |"
        )
        for ev, er in r["by_event"].items():
            ev_rows.append(
                f"| `{name}` | `{ev}` ({er['chips']}) | {er['iou']:.4f} | {er['dice']:.4f} | {er['precision']:.4f} | {er['recall']:.4f} | {er['true_area_km2']:.2f} vs {er['pred_area_km2']:.2f} km^2 |"
            )

    md = f"""# FloodAtlas Event-Held-Out Benchmark Report

- **Scope**: Bounded CPU experiment on Sen1Floods11 (`{bundle.metadata['train_chips']}` train chips / `{bundle.metadata['val_chips']}` val chips / `{len(test_chips)}` held-out test chips from unseen flood events `Bolivia` and `Spain`).
- **Leakage Controls**: Zero event overlap and zero spatial bounding-box overlap between train, validation, and test; `LabelHand == -1` NoData and invalid S1 pixels strictly masked in loss and evaluation.

## Held-Out Test Comparison (Identical 30 Chips = 120 Tiles of 256x256, CPU)
| Model | IoU | Dice | Precision | Recall | Perm-Water FP Rate | Mean Area Error / Chip | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(m_rows)}

## Per-Event Breakdown (Held-Out Bolivia & Spain)
| Model | Event (Chips) | IoU | Dice | Precision | Recall | True vs Pred Area (EPSG:6933) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(ev_rows)}
"""
    (out_dir / "benchmark.md").write_text(md, encoding="utf-8")
    return summary
