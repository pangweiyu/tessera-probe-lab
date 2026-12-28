"""Spatial split must be disjoint. A bug here silently inflates test metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from tessera_demo.config import load_config
from tessera_demo.split import make_split

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "nanjing.yaml"


def test_train_val_test_disjoint() -> None:
    cfg = load_config(CONFIG)
    split = make_split(cfg)
    split.assert_disjoint()
    s_tr, s_va, s_te = set(split.train), set(split.val), set(split.test)
    assert s_tr & s_va == set()
    assert s_tr & s_te == set()
    assert s_va & s_te == set()


def test_split_covers_all_blocks() -> None:
    cfg = load_config(CONFIG)
    split = make_split(cfg)
    total = set(split.train) | set(split.val) | set(split.test)
    assert total == set(range(cfg.split.grid * cfg.split.grid))


def test_split_is_deterministic() -> None:
    cfg = load_config(CONFIG)
    a = make_split(cfg)
    b = make_split(cfg)
    assert a.train == b.train
    assert a.val == b.val
    assert a.test == b.test


def test_split_sizes_match_config() -> None:
    cfg = load_config(CONFIG)
    split = make_split(cfg)
    assert len(split.train) == cfg.split.train_blocks
    assert len(split.val) == cfg.split.val_blocks
    assert len(split.test) == cfg.split.test_blocks


def test_invalid_config_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG.read_text().replace("train_blocks: 15", "train_blocks: 20"))
    with pytest.raises(ValueError, match="split blocks sum"):
        load_config(bad)
