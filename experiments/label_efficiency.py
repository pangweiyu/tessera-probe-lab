"""E1: how does held-out performance change as labels are removed?

Only the labelled training budget changes. Features are the frozen Tessera
embeddings, the classifier is the upstream logistic probe, the spatial split
and the test set are fixed, and the baseline sample of 82,609 pixels is the
100% anchor.

Usage:
    python experiments/label_efficiency.py
    python experiments/label_efficiency.py --fractions 0.01,0.05,0.1,0.25,0.5,1.0
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from common import (
    RESULTS_DIR,
    ROOT,
    SEEDS,
    class_counts,
    load_bundle,
    make_logreg_pipeline,
    stratified_subsample,
    timed_fit_predict,
    write_csv,
    write_run_metadata,
)
from sklearn.exceptions import ConvergenceWarning

DEFAULT_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fractions",
        default=",".join(str(f) for f in DEFAULT_FRACTIONS),
        help="comma-separated fractions of the baseline training pool",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in SEEDS),
        help="comma-separated subsampling seeds",
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "nanjing.yaml"))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    fractions = [float(x) for x in args.fractions.split(",") if x]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for frac in fractions:
        if not 0 < frac <= 1:
            raise SystemExit(f"fraction must be in (0, 1], got {frac}")

    print("Loading fixed upstream split and training pool ...", flush=True)
    bundle = load_bundle(args.config)
    cfg = bundle.cfg
    print(
        f"train pool={len(bundle.y_train):,}  test={len(bundle.y_test):,}  "
        f"classes={[int(c) for c in bundle.classes]}",
        flush=True,
    )

    rows: list[dict] = []
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="'C' was deprecated")

    for frac in fractions:
        # At 100% every seed receives the identical data and lbfgs is
        # deterministic, so a second fit would only repeat the same number.
        run_seeds = [seeds[0]] if frac == 1.0 else seeds
        for seed in run_seeds:
            X_sub, y_sub = stratified_subsample(
                bundle.X_train, bundle.y_train, frac, seed
            )
            model = make_logreg_pipeline(cfg)
            metrics, fit_s, predict_s = timed_fit_predict(
                model, X_sub, y_sub, bundle.X_test, bundle.y_test, bundle.classes
            )
            counts = class_counts(y_sub, bundle.classes)
            row = {
                "fraction": frac,
                "seed": seed,
                "n_train": len(y_sub),
                "fit_seconds": round(fit_s, 4),
                "predict_seconds": round(predict_s, 4),
                **metrics,
            }
            for cls in bundle.classes:
                row[f"n_{cls}"] = counts.get(cls, 0)
            rows.append(row)
            print(
                f"frac={frac:<5} seed={seed} n={len(y_sub):>6,}  "
                f"acc={metrics['accuracy']:.4f}  macroF1={metrics['macro_f1']:.4f}  "
                f"fit={fit_s:.1f}s",
                flush=True,
            )

    out = Path(args.out) if args.out else results_dir / "label_efficiency.csv"
    write_csv(out, rows)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)

    summary: dict[str, dict] = {}
    for frac in fractions:
        subset = [r for r in rows if r["fraction"] == frac]
        summary[str(frac)] = {
            "n_train_mean": float(np.mean([r["n_train"] for r in subset])),
            "accuracy_mean": float(np.mean([r["accuracy"] for r in subset])),
            "accuracy_std": float(np.std([r["accuracy"] for r in subset], ddof=1))
            if len(subset) > 1
            else 0.0,
            "macro_f1_mean": float(np.mean([r["macro_f1"] for r in subset])),
            "macro_f1_std": float(np.std([r["macro_f1"] for r in subset], ddof=1))
            if len(subset) > 1
            else 0.0,
            "weighted_f1_mean": float(np.mean([r["weighted_f1"] for r in subset])),
            "weighted_f1_std": float(np.std([r["weighted_f1"] for r in subset], ddof=1))
            if len(subset) > 1
            else 0.0,
            "fit_seconds_mean": float(np.mean([r["fit_seconds"] for r in subset])),
            "seeds": [r["seed"] for r in subset],
        }
    (results_dir / "label_efficiency_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Consistency check against the untouched upstream baseline artifact.
    meta_path = cfg.paths.outputs_dir / "train_meta.json"
    full = [r for r in rows if r["fraction"] == 1.0]
    if full and meta_path.exists():
        baseline_macro = json.loads(meta_path.read_text())["macro_f1_test"]
        diff = abs(full[0]["macro_f1"] - baseline_macro)
        print(
            f"baseline check: E1(100%)={full[0]['macro_f1']:.6f} "
            f"upstream train_meta={baseline_macro:.6f} diff={diff:.2e}",
            flush=True,
        )
        if diff > 1e-6:
            raise SystemExit("100% run does not match the upstream baseline artifact")

    write_run_metadata(
        results_dir / "run_metadata.json",
        {
            "experiment": "label_efficiency",
            "fractions": fractions,
            "seeds": seeds,
            "full_fraction_seeds": [seeds[0]],
            "train_blocks": bundle.split.train,
            "val_blocks": bundle.split.val,
            "test_blocks": bundle.split.test,
            "train_pool_size": len(bundle.y_train),
            "test_size": len(bundle.y_test),
        },
    )
    # Back-compat marker: write independent metadata so probe_zoo can add its own.
    (results_dir / "label_efficiency_meta.json").write_text(
        json.dumps(
            {
                "fractions": fractions,
                "seeds": seeds,
                "train_blocks": bundle.split.train,
                "val_blocks": bundle.split.val,
                "test_blocks": bundle.split.test,
                "train_pool_size": len(bundle.y_train),
                "test_size": len(bundle.y_test),
                "classes": [int(c) for c in bundle.classes],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
