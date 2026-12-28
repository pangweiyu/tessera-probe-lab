"""Render the result figures used by the README and the course report.

Reads the committed CSVs in a results directory and writes PNGs to an output
directory. Run after ``label_efficiency.py`` and ``probe_zoo.py``:

    python experiments/make_figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GREY = "#4D4D4D"


def load_csv(results: Path, name: str) -> list[dict]:
    with open(results / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean(values: list[float]) -> float:
    return float(st.mean(values))


def std(values: list[float]) -> float:
    return float(st.stdev(values)) if len(values) > 1 else 0.0


def plot_label_efficiency(results: Path, figs: Path, region: str) -> None:
    rows = load_csv(results, "label_efficiency.csv")
    fractions = sorted({float(r["fraction"]) for r in rows})
    series = [
        ("accuracy", "Overall accuracy", BLUE, "o"),
        ("macro_f1", "Macro-F1 (all classes, upstream metric)", ORANGE, "s"),
        ("macro_f1_present", "Macro-F1 (classes present in test)", GREEN, "^"),
    ]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    all_values: list[float] = []
    for key, label, color, marker in series:
        means, stds = [], []
        for frac in fractions:
            sub = [r for r in rows if float(r["fraction"]) == frac]
            means.append(mean([float(r[key]) for r in sub]))
            stds.append(std([float(r[key]) for r in sub]))
        all_values.extend([m - s for m, s in zip(means, stds)])
        all_values.extend([m + s for m, s in zip(means, stds)])
        ax.errorbar(
            [f * 100 for f in fractions],
            means,
            yerr=stds,
            marker=marker,
            color=color,
            markersize=6,
            linewidth=1.8,
            capsize=3,
            label=label,
        )

    n_train = {
        frac: round(mean([float(r["n_train"]) for r in rows if float(r["fraction"]) == frac]))
        for frac in fractions
    }
    ax.set_xscale("log")
    ax.set_xticks([f * 100 for f in fractions])
    ax.set_xticklabels(
        [f"{f * 100:.0f}%\n{n_train[f]:,}" for f in fractions], fontsize=9
    )
    ax.minorticks_off()
    ax.set_xlabel("Share of the training pool used  (absolute labelled pixels below)")
    ax.set_ylabel("Score on held-out spatial blocks")
    lo = max(0.0, math.floor((min(all_values) - 0.05) * 10) / 10)
    hi = min(1.0, math.ceil((max(all_values) + 0.05) * 10) / 10)
    ax.set_ylim(lo, hi)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_title(
        f"Label efficiency: frozen Tessera embeddings, {region} tile", fontsize=12
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    full_rows = [r for r in rows if float(r["fraction"]) == 1.0]
    full_n = int(float(full_rows[0]["n_train"])) if full_rows else max(n_train.values())
    seed_counts = [
        len([r for r in rows if float(r["fraction"]) == frac])
        for frac in fractions
        if frac < 1.0
    ]
    n_seeds = max(seed_counts) if seed_counts else 0
    fig.text(
        0.01,
        0.015,
        f"100% = full baseline ({full_n:,} labelled pixels). Error bars = ±1 SD over "
        f"{n_seeds} stratified seeds (100% is deterministic, 1 run).",
        fontsize=8,
        color=GREY,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    out = figs / "label_efficiency.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_probe_zoo(results: Path, figs: Path, region: str) -> None:
    rows = load_csv(results, "probe_zoo.csv")
    order = ["lr", "rf", "mlp"]
    display = {
        "lr": "Logistic\nregression\n(baseline)",
        "rf": "Random forest\n(100 trees)",
        "mlp": "MLP\n(64 hidden)",
    }
    models = [m for m in order if any(r["model"] == m for r in rows)]

    def ms(model: str, key: str) -> tuple[float, float]:
        sub = [float(r[key]) for r in rows if r["model"] == model]
        return mean(sub), std(sub)

    x = list(range(len(models)))
    width = 0.34
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 4.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    for offset, key, label, color in [
        (-width / 2, "accuracy", "Overall accuracy", BLUE),
        (width / 2, "macro_f1", "Macro-F1 (all classes)", ORANGE),
    ]:
        vals = [ms(m, key) for m in models]
        ax1.bar(
            [i + offset for i in x],
            [v[0] for v in vals],
            width=width,
            yerr=[v[1] for v in vals],
            capsize=3,
            color=color,
            label=label,
        )
        for i, (m, _) in enumerate(vals):
            ax1.text(i + offset, m + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([display[m] for m in models], fontsize=9)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Score on held-out spatial blocks")
    ax1.set_title("Accuracy vs. macro-F1", fontsize=11)
    ax1.legend(loc="lower right", frameon=False, fontsize=8)
    ax1.grid(axis="y", alpha=0.2, linestyle="--")
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    fit = [ms(m, "fit_seconds") for m in models]
    ax2.bar(x, [v[0] for v in fit], yerr=[v[1] for v in fit], capsize=3, color=GREEN)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for i, (m, _) in enumerate(fit):
        ax2.text(
            i, m * 1.25, f"{m:.2f}s" if m < 10 else f"{m:.1f}s",
            ha="center", va="bottom", fontsize=8,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([display[m] for m in models], fontsize=9)
    ax2.set_ylabel("Fit time (seconds, log scale)")
    ax2.set_title("Training cost", fontsize=11)
    ax2.grid(axis="y", which="both", alpha=0.2, linestyle="--")
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    fig.suptitle(
        "Probe zoo: same frozen features, same spatial split, different classifier head",
        fontsize=12,
        y=1.02,
    )
    meta_path = results / "probe_zoo_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    n_train = meta.get("train_pool_size") or int(float(rows[0]["n_train"]))
    n_test = meta.get("test_size")
    test_text = f"{int(n_test):,} held-out test pixels" if n_test else "held-out test pixels"
    seed_counts = [
        len([r for r in rows if r["model"] == model]) for model in models if model != "lr"
    ]
    n_seeds = max(seed_counts) if seed_counts else 0
    fig.text(
        0.01,
        0.01,
        f"{int(n_train):,} training pixels, {test_text}, CPU only, {region} tile. "
        f"Error bars = ±1 SD over {n_seeds} seeds (LR is deterministic, 1 run).",
        fontsize=8,
        color=GREY,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out = figs / "probe_zoo.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def copy_baseline_confusion(source: Path, figs: Path) -> None:
    if source.exists():
        dst = figs / "confusion_test.png"
        shutil.copyfile(source, dst)
        print(f"copied {dst}")
    else:
        print(f"skip confusion copy: {source} not found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(ROOT / "results" / "nanjing"))
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "figures" / "nanjing"))
    parser.add_argument("--region", default="Nanjing")
    parser.add_argument(
        "--confusion-source",
        default=str(ROOT / "outputs" / "nanjing" / "confusion_test.png"),
    )
    args = parser.parse_args()
    results = Path(args.results_dir)
    figs = Path(args.out_dir)
    figs.mkdir(parents=True, exist_ok=True)

    plot_label_efficiency(results, figs, args.region)
    if (results / "probe_zoo.csv").exists():
        plot_probe_zoo(results, figs, args.region)
    else:
        print(f"skip probe zoo plot: {results / 'probe_zoo.csv'} not found")
    copy_baseline_confusion(Path(args.confusion_source), figs)


if __name__ == "__main__":
    main()
