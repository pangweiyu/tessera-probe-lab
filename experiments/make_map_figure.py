"""Render reference-vs-prediction maps with the held-out test blocks outlined.

This is a small extension of the upstream ``scripts/render_thumbnail.py``:
the same WorldCover colours are used, but the 5x5 spatial block grid is drawn
and the five held-out test blocks are outlined so the qualitative figure
matches the evaluation protocol.

    python experiments/make_map_figure.py
    python experiments/make_map_figure.py --config configs/nanjing.yaml \
        --out docs/figures/nanjing/thumbnail.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tessera_demo.config import load_config
from tessera_demo.labels import WORLDCOVER_CLASSES, WORLDCOVER_COLORS
from tessera_demo.split import make_split


def _rgb(arr: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    for cls, color in WORLDCOVER_COLORS.items():
        mask = arr == cls
        if mask.any():
            rgb[mask] = color
    return rgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "nanjing.yaml"))
    parser.add_argument(
        "--out", default=str(ROOT / "docs" / "figures" / "nanjing" / "thumbnail.png")
    )
    parser.add_argument("--region-name", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    with rasterio.open(cfg.paths.classified_cog) as src:
        pred = src.read(1)
    with rasterio.open(cfg.paths.worldcover_tif) as src:
        truth = src.read(1)

    split = make_split(cfg)
    test_blocks = set(split.test)
    grid = cfg.split.grid
    h, w = truth.shape
    block_rows, block_cols = h // grid, w // grid
    region = args.region_name or cfg.aoi.name or "Tile"

    present = sorted(
        {
            int(c)
            for c in np.unique(np.concatenate([pred.ravel(), truth.ravel()]))
            if c in WORLDCOVER_COLORS
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.8))
    panels = [
        (truth, f"WorldCover {cfg.worldcover.year} (labels)"),
        (pred, f"Frozen Tessera {cfg.aoi.year} -> logistic probe (prediction)"),
    ]
    for ax, (arr, title) in zip(axes, panels):
        ax.imshow(_rgb(arr), interpolation="nearest")
        for i in range(1, grid):
            ax.axhline(i * block_rows - 0.5, color="white", linewidth=0.5, alpha=0.55)
            ax.axhline(i * block_rows - 0.5, color="black", linewidth=0.3, alpha=0.25)
            ax.axvline(i * block_cols - 0.5, color="white", linewidth=0.5, alpha=0.55)
            ax.axvline(i * block_cols - 0.5, color="black", linewidth=0.3, alpha=0.25)
        for bid in sorted(test_blocks):
            r, c = divmod(bid, grid)
            y0 = r * block_rows
            x0 = c * block_cols
            hh = block_rows if r < grid - 1 else h - y0
            ww = block_cols if c < grid - 1 else w - x0
            ax.add_patch(
                Rectangle(
                    (x0 - 0.5, y0 - 0.5), ww, hh,
                    fill=False, edgecolor="white", linewidth=3.0, alpha=0.95,
                )
            )
            ax.add_patch(
                Rectangle(
                    (x0 - 0.5, y0 - 0.5), ww, hh,
                    fill=False, edgecolor="black", linewidth=1.2,
                    linestyle=(0, (4, 3)), alpha=0.95,
                )
            )
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    handles = [
        mpatches.Patch(
            color=tuple(c / 255 for c in WORLDCOVER_COLORS[cls]),
            label=WORLDCOVER_CLASSES[cls],
        )
        for cls in present
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 6),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"{region} tile (lon={cfg.aoi.lon}, lat={cfg.aoi.lat}). "
        "Dashed outlines = 5 held-out test blocks; train = 15 blocks.",
        fontsize=11,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
