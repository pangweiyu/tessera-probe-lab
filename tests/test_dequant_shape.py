"""Tessera embeddings must arrive as float32 (H, W, 128).

We mock geotessera here so the test runs offline. The integration check that
*actually* hits geotessera lives in the e2e run — this test exists to lock the
contract: anything that breaks the (H, W, 128) float invariant fails CI loud.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import rasterio.transform
from rasterio.crs import CRS

from tessera_demo.config import load_config
from tessera_demo.fetch import TileEmbedding, _validate

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "nanjing.yaml"


def _fake_tile(shape: tuple[int, int, int], dtype: type = np.float32) -> TileEmbedding:
    arr = np.zeros(shape, dtype=dtype)
    return TileEmbedding(
        array=arr,
        crs=CRS.from_epsg(32631),
        transform=rasterio.transform.from_origin(0, 0, 10, 10),
    )


def test_validate_accepts_correct_shape() -> None:
    cfg = load_config(CONFIG)
    tile = _fake_tile((100, 100, 128), np.float32)
    out = _validate(tile, cfg)
    assert out.array.shape == (100, 100, 128)
    assert out.array.dtype == np.float32


def test_validate_rejects_wrong_channels() -> None:
    cfg = load_config(CONFIG)
    tile = _fake_tile((100, 100, 64), np.float32)
    with pytest.raises(ValueError, match="expected 128 channels"):
        _validate(tile, cfg)


def test_validate_rejects_non_float() -> None:
    cfg = load_config(CONFIG)
    tile = _fake_tile((100, 100, 128), np.int8)
    with pytest.raises(ValueError, match="dequantized float"):
        _validate(tile, cfg)


def test_validate_rejects_2d() -> None:
    cfg = load_config(CONFIG)
    arr = np.zeros((100, 100), dtype=np.float32)
    tile = TileEmbedding(
        array=arr,
        crs=CRS.from_epsg(32631),
        transform=rasterio.transform.from_origin(0, 0, 10, 10),
    )
    with pytest.raises(ValueError, match="3D embedding"):
        _validate(tile, cfg)


def test_fetch_tile_uses_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the cache exists, fetch_tile must not import geotessera."""
    import json

    from tessera_demo import fetch as fetch_mod

    cfg = load_config(CONFIG)
    cfg.paths.embedding_npy = tmp_path / "emb.npy"
    cfg.paths.embedding_meta_json = tmp_path / "emb.json"

    h, w, c = 50, 50, 128
    np.save(cfg.paths.embedding_npy, np.zeros((h, w, c), dtype=np.float32))
    cfg.paths.embedding_meta_json.write_text(
        json.dumps(
            {
                "crs": "EPSG:32631",
                "transform": [10.0, 0.0, 0.0, 0.0, -10.0, 0.0],
            }
        )
    )

    # Poison the geotessera import — if cache works we never reach it.
    fake = types.ModuleType("geotessera")
    fake.GeoTessera = lambda: (_ for _ in ()).throw(RuntimeError("network forbidden"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "geotessera", fake)

    tile = fetch_mod.fetch_tile(cfg)
    assert tile.array.shape == (h, w, c)
    assert tile.array.dtype == np.float32
