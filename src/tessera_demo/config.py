"""Typed config loaded from YAML. No raw dicts past this module."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class AOI(BaseModel):
    lon: float
    lat: float
    year: int
    name: str = ""
    # Optional explicit WGS84 bounding box (west, south, east, north). Used by
    # the global Zarr backend; the legacy tile API ignores it.
    bbox: list[float] | None = None


class Embedding(BaseModel):
    n_channels: int = 128
    expected_dtype: str = "int8"
    # "npy" = legacy single-tile API (v1.1-cambridge only); "zarr" = global
    # v1.1-dclimate store via GeoTesseraZarr.
    backend: str = "npy"
    dataset_version: str = "v1.1"
    dataset_variant: str = "cambridge"
    via_gateway: bool = False


class WorldCover(BaseModel):
    stac_endpoint: str
    collection: str
    year: int
    drop_classes: list[int] = Field(default_factory=list)


class Split(BaseModel):
    grid: int = 5
    train_blocks: int
    val_blocks: int
    test_blocks: int
    seed: int = 42


class TrainCfg(BaseModel):
    max_iter: int = 200
    C: float = 1.0
    subsample_per_class: int | None = None


class Paths(BaseModel):
    data_dir: Path
    outputs_dir: Path
    mlruns_dir: Path
    parquet_path: Path
    embedding_npy: Path
    embedding_meta_json: Path
    worldcover_tif: Path
    classified_cog: Path
    model_path: Path


class Config(BaseModel):
    aoi: AOI
    embedding: Embedding
    worldcover: WorldCover
    split: Split
    train: TrainCfg
    paths: Paths


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = Config(**raw)
    # Sanity: blocks must sum to grid * grid.
    total = cfg.split.train_blocks + cfg.split.val_blocks + cfg.split.test_blocks
    if total != cfg.split.grid * cfg.split.grid:
        raise ValueError(
            f"split blocks sum to {total}, expected {cfg.split.grid ** 2} "
            f"(grid={cfg.split.grid})"
        )
    return cfg
