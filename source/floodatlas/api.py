"""FastAPI geospatial tiled inference, overlay generator, GeoJSON export, and review queue for FloodAtlas."""

from __future__ import annotations

import base64
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from source.floodatlas.config import FloodAtlasConfig, get_project_root, load_config
from source.floodatlas.evaluate import compute_entropy, polygonize_flood_mask
from source.floodatlas.ingest import compute_equal_area_km2
from source.floodatlas.models import FloodModelBundle
from source.floodatlas.schemas import ChipReviewRequest, TiledInferenceRequest
from source.floodatlas.storage import FloodStorage


def _array_to_png_data_uri(rgba: np.ndarray) -> str:
    img = Image.fromarray(rgba.astype(np.uint8), mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_overlays(
    s1: np.ndarray,
    probs: np.ndarray,
    valid_s1: np.ndarray,
    threshold: float,
    lbl: np.ndarray | None,
    jrc: np.ndarray | None,
) -> dict[str, str]:
    """Generate aligned RGBA PNG data URIs for SAR composite, flood prob, uncertainty, GT, and JRC."""
    H, W = probs.shape
    # S1 false-color RGB: R=VV scaled, G=VH scaled, B=VV-VH scaled
    vv = np.clip((s1[0] + 25.0) / 25.0, 0.0, 1.0)
    vh = np.clip((s1[1] + 30.0) / 25.0, 0.0, 1.0)
    diff = np.clip(((s1[0] - s1[1]) + 2.0) / 14.0, 0.0, 1.0)
    sar_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    sar_rgba[..., 0] = np.where(valid_s1, vv * 255, 18).astype(np.uint8)
    sar_rgba[..., 1] = np.where(valid_s1, vh * 255, 22).astype(np.uint8)
    sar_rgba[..., 2] = np.where(valid_s1, diff * 255, 30).astype(np.uint8)
    sar_rgba[..., 3] = 255

    # Predicted flood confidence overlay (cyan-blue intensity)
    pred_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    pred_mask = (probs >= threshold) & valid_s1
    pred_rgba[pred_mask, 0] = 34
    pred_rgba[pred_mask, 1] = 211
    pred_rgba[pred_mask, 2] = 238
    pred_rgba[pred_mask, 3] = np.clip(probs[pred_mask] * 220, 90, 220).astype(np.uint8)

    # Entropy uncertainty heatmap (amber/red where model entropy is high)
    ent = compute_entropy(probs, valid_s1)
    unc_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    unc_rgba[..., 0] = 251
    unc_rgba[..., 1] = np.clip((1.0 - ent) * 191, 40, 200).astype(np.uint8)
    unc_rgba[..., 2] = 36
    unc_rgba[..., 3] = np.where(valid_s1 & (ent > 0.25), np.clip(ent * 210, 0, 210), 0).astype(np.uint8)

    overlays = {
        "sar_composite": _array_to_png_data_uri(sar_rgba),
        "flood_prediction": _array_to_png_data_uri(pred_rgba),
        "uncertainty": _array_to_png_data_uri(unc_rgba),
    }

    if lbl is not None:
        gt_rgba = np.zeros((H, W, 4), dtype=np.uint8)
        gt_water = (lbl == 1) & valid_s1
        gt_rgba[gt_water, 0] = 52
        gt_rgba[gt_water, 1] = 211
        gt_rgba[gt_water, 2] = 153
        gt_rgba[gt_water, 3] = 175
        overlays["ground_truth"] = _array_to_png_data_uri(gt_rgba)

    if jrc is not None:
        jrc_rgba = np.zeros((H, W, 4), dtype=np.uint8)
        jrc_m = (jrc == 1) & valid_s1
        jrc_rgba[jrc_m, 0] = 168
        jrc_rgba[jrc_m, 1] = 85
        jrc_rgba[jrc_m, 2] = 247
        jrc_rgba[jrc_m, 3] = 160
        overlays["jrc_perm_water"] = _array_to_png_data_uri(jrc_rgba)

    return overlays


def create_app(
    db_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    config: FloodAtlasConfig | None = None,
) -> FastAPI:
    root = get_project_root()
    cfg = config or load_config()
    resolved_db = Path(db_path or os.getenv("FLOODATLAS_DB_PATH") or (root / "data" / "floodatlas.db"))
    resolved_ckpt = Path(checkpoint_dir or (root / "artifacts" / "checkpoints"))
    resolved_reports = Path(reports_dir or (root / "reports"))
    storage = FloodStorage(resolved_db)

    @lru_cache(maxsize=1)
    def get_bundle() -> FloodModelBundle:
        if not (resolved_ckpt / "bundle_meta.json").exists():
            raise HTTPException(status_code=503, detail="Trained FloodAtlas bundle not found. Run scripts/train.py.")
        return FloodModelBundle.load(resolved_ckpt)

    app = FastAPI(
        title="FloodAtlas — Satellite Flood Monitoring",
        description="Research Sentinel-1 tiled flood segmentation, projection-accurate area summaries, uncertainty maps, and GeoJSON export.",
        version="0.1.0",
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_bundle_ready": (resolved_ckpt / "bundle_meta.json").exists(),
            "chip_count": len(storage.list_chips()),
            "research_only": True,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        chips = storage.list_chips()
        ingest_audit = {}
        if (resolved_reports / "ingest_audit.json").exists():
            ingest_audit = json.loads((resolved_reports / "ingest_audit.json").read_text(encoding="utf-8"))
        return {
            "research_disclaimer": "RESEARCH PROTOTYPE ONLY - NOT FOR EMERGENCY DISPATCH, EVACUATION, OR NAVIGATION GUIDANCE.",
            "chip_count": len(chips),
            "by_split": {
                s: sum(1 for c in chips if c["split"] == s) for s in ("train", "validation", "test")
            },
            "reviewed_count": sum(1 for c in chips if c["review_status"] != "pending"),
            "leakage_checks": ingest_audit.get("leakage_checks", {}),
        }

    @app.get("/api/chips")
    def list_chips(split: str | None = None) -> list[dict[str, Any]]:
        return storage.list_chips(split=split)

    def _run_chip_inference(chip_id: str, model_name: str, threshold_override: float | None = None) -> dict[str, Any]:
        chip = storage.get_chip(chip_id)
        if not chip:
            raise HTTPException(status_code=404, detail=f"Chip {chip_id} not found")
        bundle = get_bundle()
        thr = float(threshold_override) if threshold_override is not None else bundle.get_threshold(model_name)

        with rasterio.open(chip["s1_path"]) as s1_ds:
            s1 = s1_ds.read([1, 2])
            transform = s1_ds.transform
            src_crs = str(s1_ds.crs or "EPSG:4326")
            bounds = tuple(float(v) for v in s1_ds.bounds)

        lbl = None
        if Path(chip["label_path"]).exists():
            with rasterio.open(chip["label_path"]) as lds:
                lbl = lds.read(1)
        jrc = None
        if Path(chip["jrc_path"]).exists():
            with rasterio.open(chip["jrc_path"]) as jds:
                jrc = jds.read(1)

        probs, valid_s1, inf_ms = bundle.predict_chip_probs(model_name, s1, tile_size=cfg.training.tile_size)
        pred_mask = (probs >= thr) & valid_s1
        geojson_fc, pred_area_km2 = polygonize_flood_mask(
            pred_mask, transform, src_crs, chip_id, model_name, cfg.dataset.crs_equal_area
        )
        ent = compute_entropy(probs, valid_s1)
        mean_ent = float(np.mean(ent[valid_s1])) if np.any(valid_s1) else 0.0

        iou = dice = perm_fp = None
        true_area_km2 = float(chip["true_flood_area_km2"])
        if lbl is not None:
            valid = valid_s1 & (lbl != -1)
            truth = (lbl == 1) & valid
            p_v = pred_mask & valid
            tp = int(np.sum(p_v & truth))
            fp = int(np.sum(p_v & ~truth))
            fn = int(np.sum(~p_v & truth))
            iou = round(tp / max(tp + fp + fn, 1), 4)
            dice = round((2 * tp) / max(2 * tp + fp + fn, 1), 4)
            chip_area_km2 = compute_equal_area_km2(bounds, src_crs, cfg.dataset.crs_equal_area)
            true_area_km2 = round(float(np.sum(truth)) * (chip_area_km2 / max(lbl.size, 1)), 4)
            if jrc is not None:
                jrc_dry = (jrc == 1) & valid & ~truth
                perm_fp = round(int(np.sum(p_v & jrc_dry)) / max(int(np.sum(jrc_dry)), 1), 4) if np.any(jrc_dry) else 0.0

        overlays = _render_overlays(s1, probs, valid_s1, thr, lbl, jrc)
        return {
            "chip_id": chip_id,
            "event": chip["event"],
            "split": chip["split"],
            "model_name": model_name,
            "threshold_used": round(thr, 4),
            "predicted_flood_area_km2": pred_area_km2,
            "true_flood_area_km2": true_area_km2,
            "area_error_km2": round(abs(pred_area_km2 - true_area_km2), 4),
            "iou": iou,
            "dice": dice,
            "perm_water_fp_rate": perm_fp,
            "mean_uncertainty_entropy": round(mean_ent, 4),
            "inference_ms": inf_ms,
            "bounds_wgs84": chip["bounds_wgs84"],
            "geojson_feature_count": len(geojson_fc.get("features", [])),
            "geojson": geojson_fc,
            "overlays": overlays,
            "provenance": {
                "crs": chip["crs"],
                "equal_area_crs": cfg.dataset.crs_equal_area,
                "s1_sha256": chip["s1_sha256"],
                "label_sha256": chip["label_sha256"],
            },
            "advisory_notice": "RESEARCH PROTOTYPE ONLY - NOT EMERGENCY DISPATCH OR NAVIGATION",
        }

    @app.post("/api/chips/{chip_id}/infer")
    def infer_chip(chip_id: str, payload: TiledInferenceRequest) -> dict[str, Any]:
        return _run_chip_inference(chip_id, payload.model_name, payload.threshold)

    @app.get("/api/chips/{chip_id}/geojson")
    def export_chip_geojson(chip_id: str, model_name: str = "unet") -> JSONResponse:
        res = _run_chip_inference(chip_id, model_name)
        return JSONResponse(
            content=res["geojson"],
            headers={"Content-Disposition": f'attachment; filename="{chip_id}_{model_name}_flood.geojson"'},
        )

    @app.post("/api/chips/{chip_id}/review")
    def review_chip(chip_id: str, payload: ChipReviewRequest) -> dict[str, Any]:
        updated, recorded = storage.review_chip(
            chip_id=chip_id,
            status=payload.status,
            reviewer=payload.reviewer,
            note=payload.note,
            idempotency_key=payload.idempotency_key,
        )
        if not updated:
            raise HTTPException(status_code=404, detail=f"Chip {chip_id} not found")
        return {"chip": updated, "recorded": recorded, "idempotent_replay": not recorded}

    @app.get("/api/benchmark")
    def benchmark() -> dict[str, Any]:
        bpath = resolved_reports / "benchmark.json"
        if not bpath.exists():
            return {"available": False, "models": {}}
        return {"available": True, **json.loads(bpath.read_text(encoding="utf-8"))}

    frontend_dir = root / "frontend"
    if frontend_dir.exists():
        static_dir = frontend_dir / "static"
        if static_dir.exists():
            app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
