"""Linear probe on Tessera embeddings. StandardScaler + LogisticRegression, tracked in MLflow."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# MLflow >= 3.19 refuses the filesystem tracking backend unless this opt-in is
# set. The upstream demo was written against MLflow 2.x; keep its original
# "outputs/mlruns" workflow working with the newer library.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .labels import label_name
from .lakehouse import load_split
from .split import SpatialSplit


@dataclass
class TrainResult:
    model_path: str
    macro_f1_val: float
    macro_f1_test: float
    classes: list[int]


def _fit(cfg: Config, X: np.ndarray, y: np.ndarray) -> Pipeline:
    pipe = Pipeline(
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
    pipe.fit(X, y)
    return pipe


def _confusion_png(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int], path: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    # Row-normalize for readability when classes are imbalanced.
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = [label_name(c) for c in classes]
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}",
                ha="center",
                va="center",
                color="black" if cm_norm[i, j] < 0.5 else "white",
                fontsize=7,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_and_log(cfg: Config, split: SpatialSplit) -> TrainResult:
    cfg.paths.mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg.paths.mlruns_dir.resolve().as_uri())
    mlflow.set_experiment("tessera-land-cover-1tile")

    X_tr, y_tr = load_split(
        cfg,
        block_ids=split.train,
        subsample_per_class=cfg.train.subsample_per_class,
    )
    X_va, y_va = load_split(cfg, block_ids=split.val)
    X_te, y_te = load_split(cfg, block_ids=split.test)

    classes = sorted({int(c) for c in np.unique(np.concatenate([y_tr, y_va, y_te]))})

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "model": "logreg",
                "max_iter": cfg.train.max_iter,
                "C": cfg.train.C,
                "subsample_per_class": cfg.train.subsample_per_class,
                "n_train": len(y_tr),
                "n_val": len(y_va),
                "n_test": len(y_te),
                "n_classes": len(classes),
                "aoi_lon": cfg.aoi.lon,
                "aoi_lat": cfg.aoi.lat,
                "aoi_year": cfg.aoi.year,
                "grid": cfg.split.grid,
            }
        )

        pipe = _fit(cfg, X_tr, y_tr)

        for name, X, y in [("val", X_va, y_va), ("test", X_te, y_te)]:
            y_hat = pipe.predict(X)
            macro = f1_score(y, y_hat, labels=classes, average="macro", zero_division=0)
            per_class = f1_score(y, y_hat, labels=classes, average=None, zero_division=0)
            mlflow.log_metric(f"macro_f1_{name}", float(macro))
            for cls, score in zip(classes, per_class):
                mlflow.log_metric(f"f1_{name}_{label_name(cls)}", float(score))

            report = classification_report(
                y,
                y_hat,
                labels=classes,
                target_names=[label_name(c) for c in classes],
                zero_division=0,
            )
            report_path = cfg.paths.outputs_dir / f"classification_report_{name}.txt"
            report_path.write_text(report)
            mlflow.log_artifact(str(report_path))

            cm_path = cfg.paths.outputs_dir / f"confusion_{name}.png"
            _confusion_png(y, y_hat, classes, str(cm_path))
            mlflow.log_artifact(str(cm_path))

        macro_val = f1_score(
            y_va, pipe.predict(X_va), labels=classes, average="macro", zero_division=0
        )
        macro_test = f1_score(
            y_te, pipe.predict(X_te), labels=classes, average="macro", zero_division=0
        )

        cfg.paths.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": pipe, "classes": classes}, cfg.paths.model_path)
        mlflow.log_artifact(str(cfg.paths.model_path))

        meta = {
            "run_id": run.info.run_id,
            "classes": classes,
            "macro_f1_val": float(macro_val),
            "macro_f1_test": float(macro_test),
        }
        (cfg.paths.outputs_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))

    return TrainResult(
        model_path=str(cfg.paths.model_path),
        macro_f1_val=float(macro_val),
        macro_f1_test=float(macro_test),
        classes=classes,
    )
