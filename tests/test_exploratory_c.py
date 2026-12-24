"""Unit tests for plan C (gate G4). Synthetic data only."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score, roc_auc_score

from pat_mm import exploratory_c as C
from pat_mm.models.tabular import fit_predict_tabular

CFG = {"tabular": {"lr": {"Cs": [0.01, 0.1, 1.0], "inner_cv": 3, "add_missing_indicators": False,
                          "class_weight": None, "max_iter": 3000}},
       "calibration": {"method": "sigmoid", "inner_cv": 3}}


class FakeProv:
    """Provider stand-in: fixed feature matrix sliced like HAND (rep name controls the raw path)."""

    def __init__(self, X, tr, te, isp, rep="HAND"):
        self.X, self.tr, self.te, self.inner_splits, self.rep = X, tr, te, isp, rep

    def outer(self):
        return self.X[self.tr], self.X[self.te]

    def inner(self, i):
        itr, iva = self.inner_splits[i]
        return self.X[self.tr[itr]], self.X[self.tr[iva]]

    def inner_by_split(self, itr, iva):
        return self.X[self.tr[itr]], self.X[self.tr[iva]]


def _data(n=600, p=6, q=4, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, q))
    X = Z @ rng.normal(size=(q, p)) + rng.normal(size=(n, p))
    lin = X[:, 0] + Z[:, 0]
    y = (rng.random(n) < 1 / (1 + np.exp(-(lin - 1.5)))).astype(int)
    return X, Z, y


def _split(n, seed=0):
    rng = np.random.default_rng(seed)
    te = np.sort(rng.choice(n, n // 5, replace=False))
    tr = np.setdiff1d(np.arange(n), te)
    return tr, te


def test_residualiser_orthogonal_in_ols_limit():
    X, Z, _ = _data()
    r = C.Residualiser(fixed_alpha=1e-10).fit(X, Z, [])
    assert r.diag_max_abs_corr <= 1e-8
    R = r.transform(X, Z)
    assert C.max_abs_corr(R, r.zpre.transform(Z)) <= 1e-8


def test_residualiser_shrinkage_leaves_correlation_and_is_recorded():
    X, Z, _ = _data()
    r = C.Residualiser(fixed_alpha=1e4).fit(X, Z, [])
    assert r.diag_max_abs_corr > 1e-3          # documents why amendment 2 was needed


def test_residualiser_uses_fit_rows_only():
    X, Z, _ = _data()
    tr, te = _split(len(X))
    r1 = C.Residualiser().fit(X[tr], Z[tr], [])
    Z2 = Z.copy(); Z2[te] += 100.0
    X2 = X.copy(); X2[te] *= -3
    r2_ = C.Residualiser().fit(X2[tr], Z2[tr], [])
    assert r1.alpha_ == r2_.alpha_
    np.testing.assert_allclose(r1.reg.coef_, r2_.reg.coef_)
    np.testing.assert_allclose(r1.transform(X[tr], Z[tr]), r2_.transform(X2[tr], Z2[tr]))


def test_residualiser_categorical_and_missing():
    X, Z, _ = _data()
    Zc = np.column_stack([Z[:, :2], np.digitize(Z[:, 2], [-0.5, 0.5]).astype(float)])
    Zc[::17, 0] = np.nan
    X = X.copy(); X[::13, 1] = np.nan
    r = C.Residualiser(fixed_alpha=1e-10).fit(X, Zc, [2])
    R = r.transform(X, Zc)
    assert np.isfinite(R).all()
    assert r.n_z_encoded == 2 + 3


def test_c2_raw_equals_original_pipeline():
    X, Z, y = _data()
    tr, te = _split(len(X))
    isp = C.inner_splits_for(y[tr], 5, CFG)
    p, _ = C.c2_fit(FakeProv(X, tr, te, isp, "HAND"), y, None, [], "raw", CFG, 5)
    q = fit_predict_tabular("lr", X[tr], y[tr], X[te], CFG, [], 5)
    np.testing.assert_array_equal(p, q)
    p2, _ = C.c2_fit(FakeProv(X, tr, te, isp, "PAT_S"), y, None, [], "raw", CFG, 5)   # inner_features path
    np.testing.assert_allclose(p2, q, atol=1e-12)


def test_c2_test_covariates_do_not_affect_fit():
    X, Z, y = _data()
    tr, te = _split(len(X))
    isp = C.inner_splits_for(y[tr], 5, CFG)
    _, m1 = C.c2_fit(FakeProv(X, tr, te, isp), y, lambda rows: Z[rows], [], "res_all", CFG, 5)
    Z2 = Z.copy(); Z2[te] = 0.0
    _, m2 = C.c2_fit(FakeProv(X, tr, te, isp), y, lambda rows: Z2[rows], [], "res_all", CFG, 5)
    assert m1["alpha"] == m2["alpha"] and m1["inner_alphas"] == m2["inner_alphas"]
    assert m1["selected_C"] == m2["selected_C"]
    assert len(m1["inner_alphas"]) == 3


def test_c2_residualising_on_signal_covariate_lowers_auroc():
    X, Z, y = _data(n=2000, seed=3)
    tr, te = _split(len(X), 3)
    isp = C.inner_splits_for(y[tr], 1, CFG)
    raw, _ = C.c2_fit(FakeProv(X, tr, te, isp), y, None, [], "raw", CFG, 1)
    res, _ = C.c2_fit(FakeProv(X, tr, te, isp), y, lambda rows: Z[rows], [], "res_all", CFG, 1)
    assert roc_auc_score(y[te], res) < roc_auc_score(y[te], raw)


def test_target_codes():
    tab = pd.DataFrame({"education": [1, 3, 4, 5, np.nan], "marital": [1, 2, 6, 5, np.nan],
                        "food_security_adult": [1, 2, 3, 4, np.nan], "diabetes_told": [1, 2, 3, 1, np.nan],
                        "male": [0, 1, 1, 0, 1]})
    np.testing.assert_array_equal(C.target_vector(tab, "education_college"), [0, 0, 1, 1, np.nan])
    np.testing.assert_array_equal(C.target_vector(tab, "married_partner"), [1, 0, 1, 0, np.nan])
    np.testing.assert_array_equal(C.target_vector(tab, "food_secure_full"), [1, 0, 0, 0, np.nan])
    np.testing.assert_array_equal(C.target_vector(tab, "diabetes_told"), [1, 0, 0, 1, np.nan])
    np.testing.assert_array_equal(C.target_vector(tab, "male"), [0, 1, 1, 0, 1])
    with pytest.raises(ValueError):
        C.target_vector(pd.DataFrame({"male": [0, 2]}), "male")


def test_c1_permutation_only_touches_training_target():
    X, Z, _ = _data()
    t = Z[:, 0] + 0.1 * np.random.default_rng(1).normal(size=len(Z))
    y = (Z[:, 1] > 0).astype(int)
    tr, te = _split(len(X))
    isp = C.inner_splits_for(y[tr], 2, CFG)
    prov = FakeProv(np.column_stack([X, Z[:, 0]]), tr, te, isp)
    m, pred, _ = C.c1_decode(prov, t, "continuous", CFG, 2)
    mp, predp, _ = C.c1_decode(prov, t, "continuous", CFG, 2, permute_seed=9)
    assert m.all() and mp.all()
    assert r2_score(t[te], pred) > 0.9
    assert r2_score(t[te], predp) < 0.1


def test_mwf_r2_matches_sklearn_and_multiplicity():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=40), rng.normal(size=40)
    cells = [(0, np.arange(20), y[:20], p[:20]), (0, np.arange(20, 40), y[20:], p[20:])]
    v = C._mwf_r2(cells, np.ones((1, 40)))[0]
    assert v == pytest.approx((r2_score(y[:20], p[:20]) + r2_score(y[20:], p[20:])) / 2)
    W = np.ones((1, 40)); W[0, 3] = 2
    yy, pp = np.r_[y[:20], y[3]], np.r_[p[:20], p[3]]
    v2 = C._mwf_r2(cells, W)[0]
    assert v2 == pytest.approx((r2_score(yy, pp) + r2_score(y[20:], p[20:])) / 2)


def _frame(ids, y, p, folds):
    return pd.DataFrame({"seqn": ids, "y": y, "repeat": 0, "fold": folds, "p_cal": p, "p_raw": np.nan})


def test_did_observed_matches_hand_computation():
    rng = np.random.default_rng(4)
    n = 400
    ids, y, folds = np.arange(n), (rng.random(n) < 0.3).astype(int), np.arange(n) % 2
    s = {k: 1 / (1 + np.exp(-(y * w + rng.normal(size=n)))) for k, w in
         {"PAT_L|raw": 1.2, "HAND|raw": 0.8, "PAT_L|res_all": 0.5, "HAND|res_all": 0.4}.items()}
    frames = {k: _frame(ids, y, v, folds) for k, v in s.items()}

    def mwf(v):   # mean-within-fold AUROC (P*N weighted across folds, one repeat)
        num = den = 0.0
        for f in (0, 1):
            m = folds == f
            P, N = y[m].sum(), (1 - y[m]).sum()
            num += roc_auc_score(y[m], v[m]) * P * N; den += P * N
        return num / den
    want = (mwf(s["PAT_L|res_all"]) - mwf(s["HAND|res_all"])) - (mwf(s["PAT_L|raw"]) - mwf(s["HAND|raw"]))
    out = C.did(frames, "PAT_L", "HAND", n_boot=200, seed=0)
    assert out["did"] == pytest.approx(want, abs=1e-12)
    assert out["lo"] <= out["did"] <= out["hi"]


def test_joint_boot_requires_pairing():
    ids, y = np.arange(10), np.r_[np.zeros(5), np.ones(5)].astype(int)
    a = _frame(ids, y, np.arange(10.0), ids % 2)
    b = _frame(ids + 1, y, np.arange(10.0), ids % 2)
    with pytest.raises(ValueError):
        C.joint_auroc_boot({"a": a, "b": b}, 10)


def test_forbid_encoding():
    from pat_mm.models import pat_keras
    orig = pat_keras.embed, pat_keras.embed_tokens
    try:
        C.forbid_encoding()
        with pytest.raises(RuntimeError):
            pat_keras.embed(None, "S", "21k", 1, 1)
    finally:
        pat_keras.embed, pat_keras.embed_tokens = orig
