"""Unit tests for pat_mm.exploratory (plan A, gate G5): every metric against a hand computation or reference."""
import numpy as np
import pandas as pd
import pytest

from pat_mm import exploratory as E
from pat_mm.data.actigraphy import ACT_PREDICTORS


def _cv_frame(y, p, n_rep=2, k=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_rep):
        folds = rng.permutation(np.arange(len(y)) % k)
        for i in range(len(y)):
            rows.append({"seqn": 1000 + i, "y": int(y[i]), "p_cal": float(p[r][i] if np.ndim(p) == 2 else p[i]),
                         "p_raw": 0.5, "repeat": r, "fold": int(folds[i])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- labels
@pytest.mark.parametrize("lo,hi,p,reps,mean,want", [
    (0.01, 0.03, 0.01, 5, 0.02, E.LABEL_IMPROVE),
    (-0.03, -0.01, 0.01, 5, -0.02, E.LABEL_DECREASE),
    (0.01, 0.03, 0.30, 5, 0.02, E.LABEL_UNCERTAIN),
    (-0.01, 0.03, 0.01, 5, 0.02, E.LABEL_UNCERTAIN),
    (-0.01, 0.03, 0.30, 5, 0.02, E.LABEL_NONE),
    (0.01, 0.03, 0.01, 1, 0.02, E.LABEL_UNCERTAIN),          # 1 repeat cap
    (0.01, 0.03, 0.01, 5, -0.02, E.LABEL_UNCERTAIN),         # criteria disagree in direction
    (np.nan, np.nan, np.nan, 5, np.nan, E.LABEL_NONE),
])
def test_label_rule(lo, hi, p, reps, mean, want):
    assert E.label(lo, hi, p, reps, mean) == want


# ---------------------------------------------------------------- net benefit
def test_net_benefit_hand_computed():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0])
    p = np.array([.9, .4, .35, .2, .6, .15, .1, .05, .3, .5])
    t = 0.3
    treat = p >= t                     # .9 .4 .35 .6 .3 .5 -> TP 2 (idx 0, 1), FP 4
    assert treat.sum() == 6 and (treat & (y == 1)).sum() == 2
    want = 2 / 10 - 4 / 10 * t / (1 - t)
    assert E.net_benefit(y, p, t) == pytest.approx(want)


def test_net_benefit_weights_equal_expanded_data():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 40).astype(float)
    p = rng.random(40)
    w = rng.integers(0, 4, 40).astype(float)
    exp_y, exp_p = np.repeat(y, w.astype(int)), np.repeat(p, w.astype(int))
    for t in (0.05, 0.2, 0.5):
        assert E.net_benefit_w(y, p, t, w[None])[0] == pytest.approx(E.net_benefit(exp_y, exp_p, t))


def test_delta_net_benefit_identical_arms_is_zero():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    p = rng.random((2, 200))
    d = _cv_frame(y, p)
    out = E.delta_net_benefit(d, d.copy(), [0.1, 0.2], n_boot=300)
    for o in out:
        assert o["d_net_benefit"] == 0 and o["lo"] == 0 and o["hi"] == 0


def test_decision_curve_treat_all():
    y = np.array([1, 0, 0, 0] * 25)
    d = _cv_frame(y, np.full(100, 0.5), n_rep=1)
    dc = E.decision_curves({"a": d}, [0.1])
    ta = dc[dc.arm == "treat_all"].net_benefit.iloc[0]
    assert ta == pytest.approx(0.25 - 0.75 * 0.1 / 0.9)
    # p = 0.5 >= 0.1 for everyone -> the arm equals treat-all
    assert dc[dc.arm == "a"].net_benefit.iloc[0] == pytest.approx(ta)


# ---------------------------------------------------------------- operating points
def test_operating_point_matches_brute_force():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    for spec in (0.8, 0.9):
        best = None
        for thr in np.unique(p):
            pos = p >= thr
            sp = ((~pos) & (y == 0)).sum() / (y == 0).sum()
            se = (pos & (y == 1)).sum() / (y == 1).sum()
            # tie-break: same sensitivity -> higher specificity (the dominating ROC point)
            if sp >= spec and (best is None or se > best[0] or (se == best[0] and sp > best[1])):
                ppv = (pos & (y == 1)).sum() / pos.sum()
                npv = ((~pos) & (y == 0)).sum() / (~pos).sum()
                best = (se, sp, ppv, npv)
        o = E.operating_point(y, p, spec)
        assert o["sensitivity"] == pytest.approx(best[0])
        assert o["specificity"] >= spec - 1e-12
        assert o["ppv"] == pytest.approx(best[2]) and o["npv"] == pytest.approx(best[3])


# ---------------------------------------------------------------- pairing
def test_paired_on_common_rejects_label_or_id_mismatch():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 50)
    d = _cv_frame(y, rng.random(50))
    bad = d.copy()
    bad.loc[0, "y"] = 1 - bad.loc[0, "y"]
    with pytest.raises(ValueError):
        E.paired_on_common(d, bad)
    bad2 = d.copy()
    bad2.loc[0, "fold"] = (bad2.loc[0, "fold"] + 1) % 5
    with pytest.raises(ValueError):
        E.paired_on_common(d, bad2)


def test_contrast_identical_arms():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300)
    d = _cv_frame(y, rng.random((2, 300)))
    c = E.contrast(d, d.copy(), n_boot=200)
    assert c["d_auroc"] == 0 and c["label"] == E.LABEL_NONE


def test_splits_identical(tmp_path):
    for r in ("a", "b"):
        (tmp_path / r / "splits").mkdir(parents=True)
        (tmp_path / r / "splits" / "f.npz").write_bytes(b"same")
    assert E.splits_identical(tmp_path / "a", tmp_path / "b")["ok"]
    (tmp_path / "b" / "splits" / "f.npz").write_bytes(b"diff")
    assert not E.splits_identical(tmp_path / "a", tmp_path / "b")["ok"]


def test_holm_by_family():
    df = pd.DataFrame({"fam": ["x", "x", "y"], "p_centered_approx": [0.01, 0.04, 0.04]})
    out = E.add_holm(df, by="fam")
    assert out.p_holm_family.tolist() == pytest.approx([0.02, 0.04, 0.04])


# ---------------------------------------------------------------- redundancy
def _red_setup(signal_in_x: bool, seed=6):
    rng = np.random.default_rng(seed)
    n = 600
    X = rng.normal(size=(n, 4))
    z = X @ np.array([1.0, -0.5, 0.3, 0.0]) if signal_in_x else rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    # the score = label-relevant part z + label-irrelevant noise (a noise-free score would make any shrinkage
    # residual a rescaled copy of z: see test_redundancy_shrinkage_caveat)
    p = 1 / (1 + np.exp(-(z + rng.normal(scale=0.3, size=n))))
    folds = np.vstack([rng.permutation(np.arange(n) % 5) for _ in range(2)])
    seqn = np.arange(n) + 1
    rows = [{"seqn": seqn[i], "y": y[i], "p_cal": p[i], "repeat": r, "fold": folds[r, i]} for r in range(2) for i in range(n)]
    return pd.DataFrame(rows), X, seqn, folds


def test_redundancy_fully_explained_score():
    s, X, seqn, folds = _red_setup(True)
    o = E.redundancy(s, X, [], seqn, folds)
    assert o["r2_oos_mean"] > 0.85
    assert abs(o["auroc_residual"] - 0.5) < 0.06


def test_redundancy_independent_score():
    s, X, seqn, folds = _red_setup(False)
    o = E.redundancy(s, X, [], seqn, folds)
    assert o["r2_oos_mean"] < 0.02
    assert o["auroc_residual"] == pytest.approx(o["auroc_score"], abs=0.02)


def test_redundancy_rejects_fold_mismatch():
    s, X, seqn, folds = _red_setup(True)
    f2 = folds.copy()
    f2[0] = (f2[0] + 1) % 5
    with pytest.raises(ValueError):
        E.redundancy(s, X, [], seqn, f2)


# ---------------------------------------------------------------- A6 groups
def test_act_feature_groups_partition_all_predictors():
    g = E.act_feature_groups(ACT_PREDICTORS)
    flat = [c for v in g.values() for c in v]
    assert sorted(flat) == sorted(ACT_PREDICTORS) and len(flat) == len(set(flat))
    assert all(v for v in g.values())
    with pytest.raises(ValueError):
        E.act_feature_groups(["unknown_col"])


def test_redundancy_shrinkage_caveat():
    """Documented limitation: with a noise-free linear score, ridge shrinkage leaves residual = c * z, so the residual
    AUROC equals the score AUROC although R^2 ~ 1. The near-OLS sensitivity removes it."""
    rng = np.random.default_rng(7)
    n = 600
    X = rng.normal(size=(n, 3))
    z = X @ np.array([1.0, -0.5, 0.3])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    folds = np.vstack([rng.permutation(np.arange(n) % 5)])
    s = pd.DataFrame({"seqn": np.arange(n) + 1, "y": y, "p_cal": 1 / (1 + np.exp(-z)), "repeat": 0, "fold": folds[0]})
    o = E.redundancy(s, X, [], np.arange(n) + 1, folds, alphas=np.array([1e-8]))
    assert o["r2_oos_mean"] > 0.999
