"""Predict the full tile and write a tile-servable GeoTIFF with a WorldCover colormap.

Output is a tiled GeoTIFF with internal overviews — effectively a COG for our
purposes (single uint8 band, ~1200x1200). True COG validation isn't worth the
ceremony of round-tripping through a temp file at this size.
"""

from __future__ import annotations

import joblib
import numpy as np
import rasterio
from rasterio.enums import Resampling

from .config import Config
from .fetch import TileEmbedding
from .labels import WORLDCOVER_COLORS


def _build_colormap(classes: list[int]) -> dict[int, tuple[int, int, int, int]]:
    cmap: dict[int, tuple[int, int, int, int]] = {0: (0, 0, 0, 0)}
    for cls in classes:
        r, g, b = WORLDCOVER_COLORS.get(int(cls), (128, 128, 128))
        cmap[int(cls)] = (r, g, b, 255)
    return cmap


def predict_tile(cfg: Config, tile: TileEmbedding, *, chunk_rows: int = 200) -> str:
    bundle = joblib.load(cfg.paths.model_path)
    pipe = bundle["pipeline"]
    classes = bundle["classes"]

    h, w, _ = tile.array.shape
    out = np.zeros((h, w), dtype=np.uint8)

    for r0 in range(0, h, chunk_rows):
        r1 = min(r0 + chunk_rows, h)
        block = tile.array[r0:r1].reshape((r1 - r0) * w, -1).astype(np.float32)
        pred = pipe.predict(block).astype(np.uint8)
        out[r0:r1] = pred.reshape(r1 - r0, w)

    cmap = _build_colormap(classes)
    cfg.paths.classified_cog.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        cfg.paths.classified_cog,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs=tile.crs,
        transform=tile.transform,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="deflate",
    ) as dst:
        dst.write(out, 1)
        dst.write_colormap(1, cmap)
        dst.build_overviews([2, 4, 8, 16], Resampling.nearest)
        dst.update_tags(ns="rio_overview", resampling="nearest")

    return str(cfg.paths.classified_cog)
