"""Fetch ESA WorldCover labels for the tile's footprint and reproject to its grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import requests
import rioxarray
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from .config import Config
from .fetch import TileEmbedding

# WorldCover v200 class IDs we care about (others get filtered later via drop_classes).
# 10 trees, 20 shrub, 30 grass, 40 crop, 50 built, 60 bare, 70 snow, 80 water,
# 90 wetland, 95 mangrove, 100 moss.
WORLDCOVER_CLASSES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built_up",
    60: "bare",
    70: "snow_ice",
    80: "water",
    90: "wetland",
    95: "mangrove",
    100: "moss_lichen",
}

# RGB colormap used downstream for the classified COG. Pulled from the WorldCover
# v200 product user manual so QGIS layouts match published maps.
WORLDCOVER_COLORS: dict[int, tuple[int, int, int]] = {
    10: (0, 100, 0),
    20: (255, 187, 34),
    30: (255, 255, 76),
    40: (240, 150, 255),
    50: (250, 0, 0),
    60: (180, 180, 180),
    70: (240, 240, 240),
    80: (0, 100, 200),
    90: (0, 150, 160),
    95: (0, 207, 117),
    100: (250, 230, 160),
}


def _download_worldcover_tile(href: str, dest: Path) -> None:
    """Stream one WorldCover COG to a local file (atomic via a .part file)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(href, stream=True, timeout=(15, 180)) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)


def fetch_labels(cfg: Config, tile: TileEmbedding) -> np.ndarray:
    """Fetch WorldCover for the tile bbox and reproject onto the tile's pixel grid."""
    out_path = cfg.paths.worldcover_tif
    h, w = tile.array.shape[:2]

    if out_path.exists():
        with rasterio.open(out_path) as src:
            arr = src.read(1)
        if arr.shape == (h, w):
            return arr
        # Stale cache — recompute.

    # Tile bbox in tile CRS, then convert to lon/lat (WGS84) for the STAC search.
    left, top = tile.transform * (0, 0)
    right, bottom = tile.transform * (w, h)
    lon_min, lat_min, lon_max, lat_max = transform_bounds(
        tile.crs, "EPSG:4326", left, bottom, right, top
    )

    catalog = pystac_client.Client.open(
        cfg.worldcover.stac_endpoint,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[cfg.worldcover.collection],
        bbox=(lon_min, lat_min, lon_max, lat_max),
        datetime=f"{cfg.worldcover.year}-01-01/{cfg.worldcover.year}-12-31",
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No WorldCover items found at "
            f"bbox=({lon_min:.4f},{lat_min:.4f},{lon_max:.4f},{lat_max:.4f}) "
            f"year={cfg.worldcover.year}"
        )

    # WorldCover ships a single 'map' asset per item. Download the COG once to
    # data/worldcover_tiles/ and read it locally: GDAL's remote COG reads over
    # HTTPS can be extremely slow or stall on some networks, while a single
    # 30-110 MB download is quick and gets reused on every later run.
    local_dir = cfg.paths.data_dir / "worldcover_tiles"
    local_dir.mkdir(parents=True, exist_ok=True)
    pieces = []
    for item in items:
        href = item.assets["map"].href
        local_path = local_dir / f"{item.id}.tif"
        if not local_path.exists():
            _download_worldcover_tile(href, local_path)
        da = rioxarray.open_rasterio(str(local_path), masked=False).squeeze(drop=True)
        pieces.append(da)

    # Multiple tiles may cover the bbox; mosaic via xarray.combine_by_coords.
    if len(pieces) == 1:
        merged = pieces[0]
    else:
        from rioxarray.merge import merge_arrays

        merged = merge_arrays(pieces)

    # Reproject onto the Tessera tile grid (CRS + transform + shape).
    reprojected = merged.rio.reproject(
        dst_crs=tile.crs,
        shape=(h, w),
        transform=tile.transform,
        resampling=Resampling.nearest,
    )
    labels = np.asarray(reprojected.values, dtype=np.uint8)
    if labels.shape != (h, w):
        raise RuntimeError(f"reprojected labels shape {labels.shape}, expected {(h, w)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs=tile.crs,
        transform=tile.transform,
        compress="deflate",
    ) as dst:
        dst.write(labels, 1)

    return labels


def label_name(class_id: int) -> str:
    return WORLDCOVER_CLASSES.get(int(class_id), f"class_{class_id}")
