"""One-shot driver: fetch -> labels -> parquet -> train -> predict.

Each stage caches to disk so re-runs after a failure skip work already done.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import typer

# Allow `python scripts/run.py` without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera_demo.config import load_config  # noqa: E402
from tessera_demo.fetch import fetch_tile  # noqa: E402
from tessera_demo.labels import fetch_labels  # noqa: E402
from tessera_demo.lakehouse import build_pixel_parquet, class_counts  # noqa: E402
from tessera_demo.predict import predict_tile  # noqa: E402
from tessera_demo.split import make_split  # noqa: E402
from tessera_demo.train import train_and_log  # noqa: E402

app = typer.Typer(add_completion=False)


def _timeit(label: str, fn, *args, **kwargs):
    t0 = time.time()
    typer.echo(f"[{label}] starting...")
    result = fn(*args, **kwargs)
    typer.echo(f"[{label}] done in {time.time() - t0:.1f}s")
    return result


@app.command()
def main(
    config: Path = typer.Option("configs/nanjing.yaml", "--config", "-c"),
    rebuild_parquet: bool = typer.Option(False, "--rebuild-parquet"),
) -> None:
    cfg = load_config(config)

    tile = _timeit("fetch", fetch_tile, cfg)
    typer.echo(f"  embedding shape={tile.array.shape} crs={tile.crs}")

    labels = _timeit("labels", fetch_labels, cfg, tile)
    typer.echo(f"  label coverage: {(labels > 0).mean():.2%}")

    if rebuild_parquet or not cfg.paths.parquet_path.exists():
        n = _timeit("lakehouse", build_pixel_parquet, cfg, tile, labels)
        typer.echo(f"  wrote {n:,} rows to {cfg.paths.parquet_path}")
    else:
        typer.echo(f"[lakehouse] cached at {cfg.paths.parquet_path}, skipping")

    counts = class_counts(cfg)
    typer.echo("  class counts (top 5): " + ", ".join(f"{k}:{v}" for k, v in list(counts.items())[:5]))

    split = make_split(cfg)
    typer.echo(f"  split: train={split.train} val={split.val} test={split.test}")

    result = _timeit("train", train_and_log, cfg, split)
    typer.echo(f"  macro-F1 val={result.macro_f1_val:.3f}  test={result.macro_f1_test:.3f}")

    out = _timeit("predict", predict_tile, cfg, tile)
    typer.echo(f"  wrote {out}")
    typer.echo("\nOpen the COG in QGIS and the MLflow UI with:")
    typer.echo(f"  mlflow ui --backend-store-uri {cfg.paths.mlruns_dir}")


if __name__ == "__main__":
    app()
