"""Pydantic schemas for FloodAtlas API and geospatial metadata."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChipRecord(BaseModel):
    chip_id: str
    event: str
    split: Literal["train", "validation", "test"]
    crs: str
    width: int
    height: int
    bounds_wgs84: list[float]
    valid_pixel_ratio: float
    flood_pixel_ratio: float
    jrc_perm_water_ratio: float
    true_flood_area_km2: float
    total_valid_area_km2: float
    s1_sha256: str
    label_sha256: str
    review_status: Literal["pending", "confirmed_flood", "perm_water_artifact", "needs_cloud_check"] = "pending"
    reviewer: str | None = None
    review_note: str | None = None


class ChipReviewRequest(BaseModel):
    status: Literal["confirmed_flood", "perm_water_artifact", "needs_cloud_check"]
    reviewer: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)
    idempotency_key: str | None = Field(default=None, max_length=128)


class TiledInferenceRequest(BaseModel):
    model_name: Literal["unet", "deeplab", "s1_threshold"] = "unet"
    threshold: float | None = Field(default=None, ge=0.05, le=0.95)


class InferenceSummary(BaseModel):
    chip_id: str
    event: str
    model_name: str
    threshold_used: float
    predicted_flood_area_km2: float
    true_flood_area_km2: float
    area_error_km2: float
    iou: float | None
    dice: float | None
    perm_water_fp_rate: float | None
    mean_uncertainty_entropy: float
    inference_ms: float
    bounds_wgs84: list[float]
    geojson_feature_count: int
    provenance: dict[str, Any]
    advisory_notice: str = "RESEARCH PROTOTYPE ONLY - NOT EMERGENCY DISPATCH OR NAVIGATION"
