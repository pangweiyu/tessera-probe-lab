"""Build the pixel-level parquet that feeds training and querying.

One row per pixel: 128 embedding columns, the WorldCover label, the spatial
block id, and pixel/world coordinates so we can rehydrate a raster later.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio.transform

from .config import Config
from .fetch import TileEmbedding


def feature_columns(n_channels: int) -> list[str]:
    return [f"f{i:03d}" for i in range(n_channels)]


def build_pixel_parquet(
    cfg: Config,
    tile: TileEmbedding,
    labels: np.ndarray,
) -> int:
    """Flatten the (H, W, 128) cube + labels into a parquet. Returns row count."""
    h, w, c = tile.array.shape
    if labels.shape != (h, w):
        raise ValueError(f"label shape {labels.shape} != embedding spatial shape {(h, w)}")

    rows = np.arange(h, dtype=np.int32).repeat(w)
    cols = np.tile(np.arange(w, dtype=np.int32), h)

    # World coordinates of pixel centers (transform * (col + 0.5, row + 0.5)).
    xs, ys = rasterio.transform.xy(
        tile.transform,
        rows.tolist(),
        cols.tolist(),
        offset="center",
    )
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    grid = cfg.split.grid
    block_rows = h // grid
    block_cols = w // grid
    # Clamp so the last partial block (when H/W don't divide evenly) is absorbed
    # into block index grid-1, not grid.
    br = np.clip(rows // block_rows, 0, grid - 1)
    bc = np.clip(cols // block_cols, 0, grid - 1)
    block_id = (br * grid + bc).astype(np.int16)

    flat = tile.array.reshape(h * w, c).astype(np.float32)
    label_flat = labels.reshape(h * w).astype(np.uint8)

    feats = feature_columns(c)
    arrays = {
        "row": pa.array(rows),
        "col": pa.array(cols),
        "x": pa.array(xs),
        "y": pa.array(ys),
        "label": pa.array(label_flat),
        "block_id": pa.array(block_id),
    }
    for i, name in enumerate(feats):
        arrays[name] = pa.array(flat[:, i])

    table = pa.table(arrays)
    out = cfg.paths.parquet_path
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    return table.num_rows


def class_counts(cfg: Config) -> dict[int, int]:
    """Run a DuckDB GROUP BY straight against the parquet — no pandas load."""
    sql = f"""
        SELECT label, COUNT(*) AS n
        FROM read_parquet('{cfg.paths.parquet_path.as_posix()}')
        GROUP BY label
        ORDER BY n DESC
    """
    rows = duckdb.sql(sql).fetchall()
    return {int(label): int(n) for label, n in rows}


def load_split(
    cfg: Config,
    *,
    block_ids: list[int],
    subsample_per_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (X, y) for the given block ids, optionally subsampling per class."""
    feats = ", ".join(feature_columns(cfg.embedding.n_channels))
    drop = ",".join(str(c) for c in cfg.worldcover.drop_classes) or "NULL"
    blocks_sql = ",".join(str(b) for b in block_ids)

    if subsample_per_class is None:
        sql = f"""
            SELECT label, {feats}
            FROM read_parquet('{cfg.paths.parquet_path.as_posix()}')
            WHERE block_id IN ({blocks_sql})
              AND label NOT IN ({drop})
        """
    else:
        # ROW_NUMBER per class with a deterministic order; cap at subsample_per_class.
        sql = f"""
            WITH ranked AS (
                SELECT label, {feats},
                       row_number() OVER (
                           PARTITION BY label
                           ORDER BY hash(row * 100003 + col)
                       ) AS rk
                FROM read_parquet('{cfg.paths.parquet_path.as_posix()}')
                WHERE block_id IN ({blocks_sql})
                  AND label NOT IN ({drop})
            )
            SELECT label, {feats} FROM ranked WHERE rk <= {subsample_per_class}
        """
    arrow = duckdb.sql(sql).fetch_arrow_table()
    y = np.asarray(arrow.column("label"), dtype=np.uint8)
    # Stack feature columns in the locked order to preserve channel positions.
    feat_arrays = [
        np.asarray(arrow.column(f), dtype=np.float32)
        for f in feature_columns(cfg.embedding.n_channels)
    ]
    X = np.stack(feat_arrays, axis=1)
    return X, y
