"""Tests for the follow-up experiment utilities (no network or cached data needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from common import (
    evaluate,
    stratified_subsample,
    write_csv,
)


def test_stratified_subsample_keeps_every_class_and_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    y = np.array([10] * 20 + [30] * 20 + [90] * 2)
    X = rng.normal(size=(len(y), 4)).astype(np.float32)
    X1, y1 = stratified_subsample(X, y, 0.1, seed=7)
    X2, y2 = stratified_subsample(X, y, 0.1, seed=7)
    assert len(y1) == 2 + 2 + 1  # max(1, round(n * 0.1)) per class
    assert set(np.unique(y1)) == {10, 30, 90}
    assert np.array_equal(y1, y2)
    assert np.array_equal(X1, X2)


def test_stratified_subsample_full_fraction_is_identity() -> None:
    y = np.array([1, 1, 2, 2, 3])
    X = np.arange(15, dtype=np.float32).reshape(5, 3)
    Xf, yf = stratified_subsample(X, y, 1.0, seed=0)
    assert Xf is X
    assert yf is y


def test_evaluate_separates_upstream_and_present_class_macro() -> None:
    # class 20 is absent from y_true but included in the upstream label list
    y_true = np.array([10, 10, 30, 30, 30])
    y_pred = np.array([10, 30, 30, 30, 30])
    metrics = evaluate(y_true, y_pred, [10, 20, 30])
    assert abs(metrics["accuracy"] - 0.8) < 1e-12
    # upstream macro: F1(10)=2/3, F1(20)=0, F1(30)=6/7, mean ~0.508
    assert metrics["macro_f1"] < metrics["macro_f1_present"]
    assert abs(metrics["macro_f1_present"] - (2 / 3 + 6 / 7) / 2) < 1e-12
    assert metrics["f1_shrubland"] == 0.0
    assert "weighted_f1" in metrics


def test_write_csv_accepts_optional_fields(tmp_path: Path) -> None:
    rows = [{"a": 1}, {"a": 2, "extra": "x"}]
    out = tmp_path / "x.csv"
    write_csv(out, rows)
    text = out.read_text(encoding="utf-8")
    assert "a,extra" in text.splitlines()[0]
    assert "2,x" in text
    assert "1," in text
