"""Typed configuration loader for FloodAtlas."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel


class DatasetConfig(BaseModel):
    name: str
    repo_url: str
    bucket_base_url: str
    license_note: str
    crs_storage: str = "EPSG:4326"
    crs_equal_area: str = "EPSG:6933"


class SubsetConfig(BaseModel):
    train_events: dict[str, int]
    validation_events: dict[str, int]
    test_events: dict[str, int]


class TrainingConfig(BaseModel):
    tile_size: int = 256
    batch_size: int = 8
    unet_epochs: int = 12
    deeplab_epochs: int = 8
    learning_rate: float = 0.001
    val_threshold_grid: list[float]
    s1_vh_threshold_grid: list[float]


class FloodAtlasConfig(BaseModel):
    seed: int = 42
    dataset: DatasetConfig
    subset: SubsetConfig
    training: TrainingConfig


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> FloodAtlasConfig:
    root = get_project_root()
    path = Path(config_path or os.getenv("FLOODATLAS_CONFIG_PATH") or (root / "config" / "default.yaml"))
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return FloodAtlasConfig.model_validate(raw)
