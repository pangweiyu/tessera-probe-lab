"""Spatial block split. No random pixels — they leak neighbors and inflate accuracy."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .config import Config


@dataclass(frozen=True)
class SpatialSplit:
    train: list[int]
    val: list[int]
    test: list[int]

    def assert_disjoint(self) -> None:
        s_train, s_val, s_test = set(self.train), set(self.val), set(self.test)
        if s_train & s_val:
            raise AssertionError(f"train/val overlap: {sorted(s_train & s_val)}")
        if s_train & s_test:
            raise AssertionError(f"train/test overlap: {sorted(s_train & s_test)}")
        if s_val & s_test:
            raise AssertionError(f"val/test overlap: {sorted(s_val & s_test)}")


def make_split(cfg: Config) -> SpatialSplit:
    n_blocks = cfg.split.grid * cfg.split.grid
    block_ids = list(range(n_blocks))

    rng = random.Random(cfg.split.seed)
    rng.shuffle(block_ids)

    n_tr = cfg.split.train_blocks
    n_va = cfg.split.val_blocks
    train = sorted(block_ids[:n_tr])
    val = sorted(block_ids[n_tr : n_tr + n_va])
    test = sorted(block_ids[n_tr + n_va :])

    split = SpatialSplit(train=train, val=val, test=test)
    split.assert_disjoint()
    return split
