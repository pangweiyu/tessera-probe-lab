"""Render a PNG thumbnail of the classified COG + the WorldCover reference for the README."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera_demo.config import load_config  # noqa: E402
from tessera_demo.labels import WORLDCOVER_CLASSES, WORLDCOVER_COLORS  # noqa: E402


def _rgb(arr: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    for cls, color in WORLDCOVER_COLORS.items():
        mask = arr == cls
        if mask.any():
            rgb[mask] = color
    return rgb


def main(config: str = "configs/nanjing.yaml") -> None:
    cfg = load_config(config)

    with rasterio.open(cfg.paths.classified_cog) as src:
        pred = src.read(1)
    with rasterio.open(cfg.paths.worldcover_tif) as src:
        truth = src.read(1)

    present = sorted({int(c) for c in np.unique(np.concatenate([pred.ravel(), truth.ravel()])) if c in WORLDCOVER_COLORS})

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].imshow(_rgb(truth))
    axes[0].set_title(f"WorldCover {cfg.worldcover.year} (labels)")
    axes[0].axis("off")
    axes[1].imshow(_rgb(pred))
    axes[1].set_title(f"Linear probe on Tessera {cfg.aoi.year} (prediction)")
    axes[1].axis("off")

    handles = [
        mpatches.Patch(color=tuple(c / 255 for c in WORLDCOVER_COLORS[cls]), label=WORLDCOVER_CLASSES[cls])
        for cls in present
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), frameon=False)
    fig.suptitle(f"{cfg.aoi.name or 'Tile'} @ lon={cfg.aoi.lon}, lat={cfg.aoi.lat}")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))

    out = cfg.paths.outputs_dir / "thumbnail.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
