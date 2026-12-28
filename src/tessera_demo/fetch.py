"""Fetch one precomputed Tessera tile and cache the dequantized array to disk.

The geotessera library does the int8 * scales dequantization internally and hands
back float32, so this module mostly handles caching + invariant checks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import rasterio.transform
from rasterio.crs import CRS

from .config import Config


@dataclass
class TileEmbedding:
    """One Tessera tile loaded into memory."""

    array: np.ndarray  # (H, W, 128) float32
    crs: CRS
    transform: rasterio.transform.Affine

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.array.shape  # type: ignore[return-value]


def fetch_tile(cfg: Config, *, force: bool = False) -> TileEmbedding:
    """Fetch (or load cached) Tessera embedding for the configured AOI."""
    npy_path = cfg.paths.embedding_npy
    meta_path = cfg.paths.embedding_meta_json

    if not force and npy_path.exists() and meta_path.exists():
        array = np.load(npy_path)
        meta = json.loads(meta_path.read_text())
        crs = CRS.from_string(meta["crs"])
        transform = rasterio.transform.Affine(*meta["transform"])
        return _validate(TileEmbedding(array=array, crs=crs, transform=transform), cfg)

    backend = cfg.embedding.backend
    if backend == "npy":
        # Legacy single-tile API (published for the Cambridge variant only).
        from geotessera import GeoTessera

        # Keep both the manifest cache and downloaded tiles inside the project's
        # data directory. Besides making the cache easy to find and delete, this
        # matters on restricted Windows shells where a Python child process is
        # not allowed to create directories under %LOCALAPPDATA%.
        cache_dir = cfg.paths.data_dir / "geotessera_cache"
        embeddings_dir = cfg.paths.data_dir / "geotessera_tiles"
        cache_dir.mkdir(parents=True, exist_ok=True)
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        gt = GeoTessera(
            dataset_version=cfg.embedding.dataset_version,
            dataset_variant=cfg.embedding.dataset_variant,
            cache_dir=cache_dir,
            embeddings_dir=embeddings_dir,
        )
        array, crs, transform = gt.fetch_embedding(
            lon=cfg.aoi.lon,
            lat=cfg.aoi.lat,
            year=cfg.aoi.year,
        )
    elif backend == "zarr":
        # Global v1.1-dclimate store. It is a different embedding variant from
        # the Cambridge NPY tiles, so never mix the two in one classifier.
        from geotessera import GeoTesseraZarr
        from geotessera.registry import zarr_store_url

        cache_dir = cfg.paths.data_dir / "tessera_zarr_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        gt = GeoTesseraZarr(
            store_url=zarr_store_url(
                cfg.embedding.dataset_version, cfg.embedding.dataset_variant
            ),
            cache_dir=cache_dir,
            via_gateway=cfg.embedding.via_gateway,
        )
        if cfg.aoi.bbox is not None:
            if len(cfg.aoi.bbox) != 4:
                raise ValueError(
                    f"aoi.bbox must be [west, south, east, north], got {cfg.aoi.bbox}"
                )
            bbox = tuple(cfg.aoi.bbox)
        else:
            # A 0.1-degree cell centred on (lon, lat), matching the tessera grid.
            bbox = (
                cfg.aoi.lon - 0.05,
                cfg.aoi.lat - 0.05,
                cfg.aoi.lon + 0.05,
                cfg.aoi.lat + 0.05,
            )
        array, transform, crs = gt.read_region(bbox, year=cfg.aoi.year)
        # GeoTesseraZarr returns the CRS as a string ("EPSG:32650"); normalize
        # it so the same TileEmbedding/meta code works for both backends.
        crs = CRS.from_user_input(crs)
    else:
        raise ValueError(
            f"unknown embedding.backend {backend!r}; expected 'npy' or 'zarr'"
        )

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, array)
    meta_path.write_text(
        json.dumps(
            {
                "crs": crs.to_string(),
                "transform": list(transform)[:6],
                "lon": cfg.aoi.lon,
                "lat": cfg.aoi.lat,
                "year": cfg.aoi.year,
                "backend": backend,
                "dataset_version": cfg.embedding.dataset_version,
                "dataset_variant": cfg.embedding.dataset_variant,
                "bbox": cfg.aoi.bbox,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            },
            indent=2,
        )
    )
    return _validate(TileEmbedding(array=array, crs=crs, transform=transform), cfg)


def _validate(tile: TileEmbedding, cfg: Config) -> TileEmbedding:
    if tile.array.ndim != 3:
        raise ValueError(f"expected 3D embedding, got shape {tile.array.shape}")
    if tile.array.shape[2] != cfg.embedding.n_channels:
        raise ValueError(
            f"expected {cfg.embedding.n_channels} channels, got {tile.array.shape[2]}. "
            "Tessera embedding layout changed — re-check geotessera version."
        )
    # After dequantization the array must be float; an int dtype here means
    # geotessera handed us raw quantized bytes and our pipeline would silently
    # train on the wrong values.
    if not np.issubdtype(tile.array.dtype, np.floating):
        raise ValueError(
            f"expected dequantized float embedding, got dtype {tile.array.dtype}"
        )
    return tile
