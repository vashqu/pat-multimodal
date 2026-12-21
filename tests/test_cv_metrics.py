import numpy as np
from pat_mm.cv import make_folds, split
from pat_mm import metrics as M


def test_folds_partition_and_determinism_and_stratification():
    y = (np.random.default_rng(0).random(500) < 0.1).astype(int)
    f1, f2 = make_folds(y, 5, 3, seed=7), make_folds(y, 5, 3, seed=7)
    assert (f1 == f2).all() and f1.shape == (3, 500)
    for r in range(3):
        tr, te = split(f1, r, 2)
        assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == 500
        counts = [y[f1[r] == k].sum() for k in range(5)]
        assert max(counts) - min(counts) <= 1                      # stratified
    assert not (f1[0] == f1[1]).all()                              # repeats differ


def test_metrics_and_paired_bootstrap():
    rng = np.random.default_rng(1)
    y = (rng.random(800) < 0.2).astype(int)
    good = y * 1.0 + rng.normal(0, 1, 800)
    bad = rng.normal(0, 1, 800)
    assert M.auroc(y, good) > 0.7 and abs(M.auroc(y, bad) - 0.5) < 0.1
    d = M.paired_bootstrap_diff(y, good, bad, n_boot=200)
    assert d["lo"] > 0 and d["diff"] > 0.2
    same = M.paired_bootstrap_diff(y, good, good, n_boot=100)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0
    a, lo, hi = M.bootstrap_ci(y, good, n_boot=200)
    assert lo < a < hi
