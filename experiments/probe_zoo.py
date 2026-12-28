"""E2: is a more complex classifier head worth it on frozen embeddings?

Same 82,609-row training pool, same 5x5 spatial split, same 165,155-row test
set, same metric definitions as E1. We only swap the head:

    lr   - upstream StandardScaler + LogisticRegression (balanced)
    rf   - RandomForestClassifier (100 trees, balanced_subsample)
    mlp  - StandardScaler + MLPClassifier(64 hidden units, early stopping)

Usage:
    python experiments/probe_zoo.py
    python experiments/probe_zoo.py --models lr,rf,mlp --seeds 0,1,2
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
    load_bundle,
    make_logreg_pipeline,
    timed_fit_predict,
    write_csv,
    write_run_metadata,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(name: str, seed: int, cfg):
    if name == "lr":
        return make_logreg_pipeline(cfg)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "mlp":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64,),
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        batch_size=256,
                        learning_rate_init=1e-3,
                        max_iter=60,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=5,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise SystemExit(f"unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="lr,rf,mlp")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS[:3]))
    parser.add_argument("--config", default=str(ROOT / "configs" / "nanjing.yaml"))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading fixed upstream split and training pool ...", flush=True)
    bundle = load_bundle(args.config)
    cfg = bundle.cfg
    print(
        f"train pool={len(bundle.y_train):,}  test={len(bundle.y_test):,}",
        flush=True,
    )

    rows: list[dict] = []
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="'C' was deprecated")

    for name in models:
        # LogisticRegression with lbfgs is deterministic: one seed is enough.
        # RF and MLP are stochastic, so we repeat them over the seed list.
        run_seeds = [seeds[0]] if name == "lr" else seeds
        for seed in run_seeds:
            model = build_model(name, seed, cfg)
            metrics, fit_s, predict_s = timed_fit_predict(
                model, bundle.X_train, bundle.y_train,
                bundle.X_test, bundle.y_test, bundle.classes,
            )
            row = {
                "model": name,
                "seed": seed,
                "n_train": len(bundle.y_train),
                "fit_seconds": round(fit_s, 4),
                "predict_seconds": round(predict_s, 4),
                **metrics,
            }
            if name == "mlp":
                row["extra"] = f"n_iter={getattr(model[-1], 'n_iter_', None)}"
            rows.append(row)
            print(
                f"model={name:<3} seed={seed}  acc={metrics['accuracy']:.4f}  "
                f"macroF1={metrics['macro_f1']:.4f}  weightedF1={metrics['weighted_f1']:.4f}  "
                f"fit={fit_s:.1f}s  predict={predict_s:.1f}s",
                flush=True,
            )

    out = Path(args.out) if args.out else results_dir / "probe_zoo.csv"
    write_csv(out, rows)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)

    summary: dict[str, dict] = {}
    for name in models:
        subset = [r for r in rows if r["model"] == name]
        summary[name] = {
            "accuracy_mean": float(np.mean([r["accuracy"] for r in subset])),
            "macro_f1_mean": float(np.mean([r["macro_f1"] for r in subset])),
            "macro_f1_std": float(np.std([r["macro_f1"] for r in subset], ddof=1))
            if len(subset) > 1
            else 0.0,
            "weighted_f1_mean": float(np.mean([r["weighted_f1"] for r in subset])),
            "weighted_f1_std": float(np.std([r["weighted_f1"] for r in subset], ddof=1))
            if len(subset) > 1
            else 0.0,
            "fit_seconds_mean": float(np.mean([r["fit_seconds"] for r in subset])),
            "predict_seconds_mean": float(np.mean([r["predict_seconds"] for r in subset])),
            "seeds": [r["seed"] for r in subset],
        }
    (results_dir / "probe_zoo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    write_run_metadata(
        results_dir / "probe_zoo_meta.json",
        {
            "experiment": "probe_zoo",
            "models": models,
            "seeds": seeds,
            "train_blocks": bundle.split.train,
            "val_blocks": bundle.split.val,
            "test_blocks": bundle.split.test,
            "train_pool_size": len(bundle.y_train),
            "test_size": len(bundle.y_test),
            "classes": [int(c) for c in bundle.classes],
            "notes": {
                "lr": "StandardScaler + LogisticRegression(C=1.0, class_weight=balanced, lbfgs, max_iter=1000)",
                "rf": "RandomForest(100 trees, max_depth=20, min_samples_leaf=2, class_weight=balanced_subsample, n_jobs=-1)",
                "mlp": "StandardScaler + MLP(64 hidden, relu, adam, batch=256, early_stopping=True, validation_fraction=0.1, max_iter=60)",
            },
        },
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
