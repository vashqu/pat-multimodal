"""Repeated stratified K-fold with deterministic, saved fold assignments (identical across arms)."""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold


def make_folds(y: np.ndarray, n_splits: int = 5, n_repeats: int = 5, seed: int = 0, stratify: bool = True) -> np.ndarray:
    """Return fold ids of shape (n_repeats, n): entry [r, i] is the test fold of sample i in repeat r."""
    y = np.asarray(y)
    out = np.empty((n_repeats, len(y)), dtype=np.int8)
    for r in range(n_repeats):
        cv = (StratifiedKFold if stratify else KFold)(n_splits=n_splits, shuffle=True, random_state=seed + 1000 * r)
        for f, (_, te) in enumerate(cv.split(np.zeros(len(y)), y)):
            out[r, te] = f
    return out


def split(folds: np.ndarray, repeat: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
    te = np.flatnonzero(folds[repeat] == fold)
    tr = np.flatnonzero(folds[repeat] != fold)
    return tr, te
