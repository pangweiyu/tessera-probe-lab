"""Shared data loading, metrics, and probe helpers for the follow-up experiments.

Everything here reuses the upstream tessera-demo split and feature pipeline so
that the only thing changing between runs is the factor under study (the
labelled training budget, or the classifier head).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tessera_demo.config import load_config
from tessera_demo.labels import WORLDCOVER_CLASSES, label_name
from tessera_demo.lakehouse import load_split
from tessera_demo.split import SpatialSplit, make_split

RESULTS_DIR = ROOT / "results" / "nanjing"
SEEDS = [0, 1, 2, 3, 4]


@dataclass
class DataBundle:
    cfg: object
    split: SpatialSplit
    classes: list[int]
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_bundle(config_path: str | Path | None = None) -> DataBundle:
    """Load the exact train/test data for a config (default: configs/nanjing.yaml)."""
    cfg = load_config(config_path or (ROOT / "configs" / "nanjing.yaml"))
    split = make_split(cfg)
    X_tr, y_tr = load_split(
        cfg,
        block_ids=split.train,
        subsample_per_class=cfg.train.subsample_per_class,
    )
    X_va, y_va = load_split(cfg, block_ids=split.val)
    X_te, y_te = load_split(cfg, block_ids=split.test)
    classes = sorted(
        {int(c) for c in np.unique(np.concatenate([y_tr, y_va, y_te]))}
    )
    # The validation feature matrix is only needed to reproduce the class set.
    del X_va, y_va
    return DataBundle(cfg, split, classes, X_tr, y_tr, X_te, y_te)


def make_logreg_pipeline(cfg) -> Pipeline:
    """Byte-for-byte the upstream linear probe (same scaler, solver, C, weights)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=cfg.train.max_iter,
                    C=cfg.train.C,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def stratified_subsample(
    X: np.ndarray, y: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Take ~fraction of each class, with at least one row per class.

    This deliberately trains on fewer *labels* only: the feature vectors are
    unchanged Tessera embeddings, and the held-out test set is never touched.
    """
    if fraction >= 1.0:
        return X, y
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        n = max(1, round(len(idx) * fraction))
        n = min(n, len(idx))
        keep.append(rng.choice(idx, size=n, replace=False))
    idx = np.sort(np.concatenate(keep))
    return X[idx], y[idx]


def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]
) -> dict[str, float]:
    """Overall accuracy, weighted F1, upstream macro-F1, and present-class macro-F1."""
    present = sorted({int(c) for c in np.unique(y_true)})
    per_class = f1_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
        ),
        "macro_f1_present": float(
            f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)
        ),
    }
    for cls, score in zip(classes, per_class):
        out[f"f1_{label_name(cls)}"] = float(score)
    return out


def class_counts(y: np.ndarray, classes: list[int]) -> dict[int, int]:
    return {int(c): int((y == c).sum()) for c in classes}


def timed_fit_predict(model, X_tr, y_tr, X_te, y_te, classes):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_hat = model.predict(X_te)
    predict_s = time.perf_counter() - t0
    metrics = evaluate(y_te, y_hat, classes)
    return metrics, fit_s, predict_s


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write list-of-dicts to CSV without requiring pandas."""
    import csv

    if not rows:
        raise ValueError("no rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Rows may carry optional fields (e.g. MLP's n_iter); take the union in
    # first-seen order so DictWriter accepts every row.
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_run_metadata(path: Path, extra: dict | None = None) -> None:
    """Record environment versions + upstream provenance next to the results."""
    import importlib.metadata as md

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    data = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": ver("numpy"),
        "scikit-learn": ver("scikit-learn"),
        "rasterio": ver("rasterio"),
        "geotessera": ver("geotessera"),
        "mlflow": ver("mlflow"),
        "duckdb": ver("duckdb"),
        "upstream_repo": "https://github.com/isan-miguel/tessera-demo",
        "upstream_commit": (ROOT / ".upstream-commit").read_text().strip()
        if (ROOT / ".upstream-commit").exists()
        else None,
        "class_names": WORLDCOVER_CLASSES,
    }
    if extra:
        data.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
