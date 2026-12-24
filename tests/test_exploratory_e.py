"""Unit tests for plan E. Synthetic data only (plus the released PAT-L weights, if present)."""
import json

import numpy as np
import pandas as pd
import pytest

from pat_mm import exploratory as E
from pat_mm import exploratory_c as C
from pat_mm import exploratory_d as D
from pat_mm import exploratory_e as X
from pat_mm.models.pat_keras import weights_path
from pat_mm.models.tabular import fit_predict_tabular
from pat_mm.paths import ROOT
from tests.test_exploratory_c import CFG, FakeProv, _data, _split


def _cfg(Cs):
    return {**CFG, "tabular": {"lr": {**CFG["tabular"]["lr"], "Cs": Cs}}}


def test_published_grid_is_inside_the_wide_grid():
    assert set(X.GRIDS["published"]) < set(X.GRIDS["wide"]) and all(g == sorted(g) for g in X.GRIDS.values())


@pytest.mark.parametrize("n,seed", [(600, 0), (300, 3)])
def test_both_grids_match_the_original_pipeline(n, seed):
    """Mixed numeric / categorical / missing design, weak signal so that the two grids select different C values."""
    A, Z, y = _data(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    Z = np.column_stack([Z, rng.integers(0, 4, n).astype(float), rng.normal(size=(n, 30))])
    Z[rng.random(Z.shape) < 0.05] = np.nan
    cat, (tr, te) = [4], _split(n)
    isp = C.inner_splits_for(y[tr], 5, CFG)
    for act in ("none", "HAND", "PAT_L"):
        T = Z if act == "none" else np.concatenate([Z, A], axis=1)
        res = X.fit_cell(Z, cat, act, FakeProv(A, tr, te, isp, act), y, tr, te, CFG, 5)
        for g, Cs in X.GRIDS.items():
            info = {}
            ref = fit_predict_tabular("lr", T[tr], y[tr], T[te], _cfg(Cs), cat, 5, info=info)
            assert res[g][1] == info["selected_C"]
            np.testing.assert_allclose(res[g][0], ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("act", ["HAND", "PAT_L"])
def test_activity_alone_keeps_the_stored_precision(act, monkeypatch):
    """No covariates: float32 embeddings must stay float32, as in `arms.fit_predict` (plan E, amendment 2). Strongly correlated columns,
    where the two precisions give visibly different fits."""
    n, rng = 600, np.random.default_rng(1)
    A = (rng.normal(size=(n, 3)) @ rng.normal(size=(3, 40)) + 0.01 * rng.normal(size=(n, 40))).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(1.5 - A[:, 0]))).astype(int)
    tr, te = _split(n)
    isp, seen, real = C.inner_splits_for(y[tr], 5, CFG), [], X.fit_two_grids
    monkeypatch.setattr(X, "fit_two_grids", lambda X_tr, *a, **k: seen.append(X_tr.dtype) or real(X_tr, *a, **k))
    prov = FakeProv(A, tr, te, isp, act)
    res = X.fit_cell(np.empty((n, 0)), [], act, prov, y, tr, te, CFG, 5)
    assert seen == [np.float32]
    inner = None if act == "HAND" else (lambda itr, iva: prov.inner_by_split(itr, iva))
    for g, Cs in X.GRIDS.items():
        ref = lambda M_: fit_predict_tabular("lr", M_[tr], y[tr], M_[te], _cfg(Cs), [], 5)
        np.testing.assert_array_equal(res[g][0], fit_predict_tabular("lr", A[tr], y[tr], A[te], _cfg(Cs), [], 5, inner_features=inner))
        assert np.abs(res[g][0] - ref(A.astype(float))).max() > 0          # the test can tell the two precisions apart


def test_existing_models_are_refitted_at_the_main_run_penalty():
    """Plan E, amendment 3: "published" uses the given C whatever this computer would choose; "own" and "wide" select as before."""
    A, Z, cat, y, tr, te, isp = _mixed()
    for act in ("none", "PAT_L"):
        f = lambda grids: X.fit_cell(Z, cat, act, FakeProv(A, tr, te, isp, act), y, tr, te, CFG, 5, grids=grids)
        free = f(X.GRIDS)
        for c in X.GRIDS["published"]:
            res = f(X.stored_grids(c))
            assert res["published"][1] == c and res["own"][1] == free["published"][1] and res["wide"][1] == free["wide"][1]
            np.testing.assert_array_equal(res["own"][0], free["published"][0])
            np.testing.assert_array_equal(res["wide"][0], free["wide"][0])
            T = Z if act == "none" else np.concatenate([Z, A], axis=1)
            np.testing.assert_allclose(res["published"][0], fit_predict_tabular("lr", T[tr], y[tr], T[te], _cfg([c]), cat, 5), atol=1e-12)
    with pytest.raises(ValueError):
        X.stored_grids(0.02)


def test_recorded_penalties_cover_every_gated_model():
    C_main = json.loads((ROOT / X.STORED_C).read_text())["C"]
    assert set(C_main) == set(D.TASKS)
    for t in D.TASKS:
        assert set(C_main[t]) == {arm for _, arm in X.STORED.values()}
        assert all(len(v) == 25 and set(v) <= set(X.GRIDS["published"]) for v in C_main[t].values())
    assert C_main["depression"]["l4_probe_S__lr"][5 * 2 + 2] == 1.0 and C_main["benzo"]["l4_probe_L__lr"][5 * 1 + 1] == 0.3          # the two stopped folds


def test_grids_can_differ_and_edge_share_counts_folds():
    res = {"published": (np.zeros(3), 0.003), "wide": (np.zeros(3), 1e-3)}
    p = pd.concat([X.pred_rows(res, 6, "none", 0, f, np.arange(3), np.zeros(3)) for f in range(2)])
    s = X.grid_edge_shares(p).set_index("grid")
    assert s.at_lower_edge["published"] == 1 and s.at_lower_edge["wide"] == 0 and (s.n_folds == 2).all() and (s.at_upper_edge == 0).all()
    top = X.pred_rows({"wide": (np.zeros(3), 1.0)}, 6, "none", 0, 0, np.arange(3), np.zeros(3))
    assert X.grid_edge_shares(top).at_upper_edge[0] == 1


def test_common_scale_keeps_component_variances_and_uses_training_rows_only():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(400, 3)) * [10, 1, 0.1]
    s = X.CommonScaler().fit(A[:300])
    B = s.transform(A[:300])
    np.testing.assert_allclose(B.std(0) / B.std(0)[0], A[:300].std(0) / A[:300].std(0)[0])
    assert B.var(0).mean() == pytest.approx(1) and np.allclose(s.transform(A[300:]), (A[300:] - A[:300].mean(0)) / s.scale_)
    # rescaling every column by its own factor changes this fit, but not the standardised one
    y = (A[:, 2] * 10 + rng.normal(size=400) > 0).astype(int)
    tr, te = np.arange(300), np.arange(300, 400)
    f = lambda M, common: X.fit_cell(M, [], "none", None, y, tr, te, CFG, 0, common_scale=common)["published"][0]
    np.testing.assert_allclose(f(A, False), f(A * [0.1, 1, 10], False), atol=1e-6)
    assert np.abs(f(A, True) - f(A * [0.1, 1, 10], True)).max() > 1e-2


def test_effective_dims_and_column_agreement():
    z = np.random.default_rng(0).normal(size=(5000, 4))
    assert X.effective_dims(z) == pytest.approx(4, abs=0.05) and X.effective_dims(z[:, :1] + 1e-6 * z) == pytest.approx(1, abs=0.01)
    np.testing.assert_allclose(X.column_agreement(z, 3 * z + 1), 1)


def _frames(names, n=200):
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.3).astype(int)
    out = {k: [] for k in names}
    for r in range(2):
        fold = rng.permutation(n) % 5
        for i, k in enumerate(names):
            out[k].append(pd.DataFrame({"repeat": r, "fold": fold, "seqn": np.arange(n), "y": y,
                                        "p_cal": 1 / (1 + np.exp(-(0.3 * i * y + rng.normal(size=n))))}))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def test_evaluate_cells_matches_pairwise_contrast_and_averages_cells():
    fr = _frames(["a", "b", "c"])
    auc, con = X.evaluate_cells(fr, [("c-a", ["c"], ["a"]), ("c-mean", ["c"], ["a", "b"])], n_boot=200, seed=3)
    ref = E.contrast(fr["c"].assign(p_raw=np.nan), fr["a"].assign(p_raw=np.nan), n_boot=200, seed=3)
    for k, v in {"d_auroc": "d_auroc", "lo": "d_auroc_lo", "hi": "d_auroc_hi", "cvt_p_approx": "cvt_p_approx"}.items():
        assert con.iloc[0][k] == pytest.approx(ref[v], abs=1e-12)
    assert con.label[0] == ref["label"]
    A = auc.set_index("cell").auroc
    assert con.d_auroc[1] == pytest.approx(A["c"] - (A["a"] + A["b"]) / 2, abs=1e-12)
    d = np.array([A["c"] - A["a"], A["c"] - A["b"]])          # the same contrast for each seed
    assert np.isnan(con.n_seeds[0]) and con.n_seeds[1] == 2 and con.n_seeds_same_sign[1] == (np.sign(d) == np.sign(d.mean())).sum()
    np.testing.assert_allclose([con.seed_d_min[1], con.seed_d_max[1], con.seed_d_sd[1]], [d.min(), d.max(), d.std(ddof=1)])


def test_scaler_cohort_uses_adults_with_valid_wear():
    n = 4
    wk = {"seqn": np.arange(n) + 62161, "x": np.ones((n, 10080), np.float32), "wear": np.ones((n, 10080), np.int8), "qc": np.zeros((n, 10080), np.uint8)}
    wk["wear"][1, 3 * 1440:] = 3                              # three valid days only
    age = pd.Series([30.0, 40.0, 17.0, 18.0], index=wk["seqn"].astype(float))
    assert X.scaler_rows_2011(wk, age, {"cohort": {"min_valid_minutes": 600, "min_valid_days": 4}}).tolist() == [0, 3]


@pytest.mark.skipif(not weights_path("L").exists(), reason="PAT-L weights absent")
def test_encoders_pretrained_matches_embed_and_untrained_is_seeded():
    from pat_mm.models import pat_keras as K
    Z = np.random.default_rng(0).normal(size=(2, 10080)).astype(np.float32)
    orig = K.embed.__globals__["load_encoder"]                # `embed` itself may be disabled by another test's G1 guard
    enc = X.make_encoder("PAT_L_pretrained")
    pre = X.pooled(enc, Z)
    np.testing.assert_allclose(pre, np.asarray(orig("L")(Z, training=False)).mean(axis=1), atol=1e-4)
    w = {n: [v.copy() for v in X.make_encoder(n).get_weights()] for n in X.UNTRAINED[:2]}
    again = X.make_encoder(X.UNTRAINED[0]).get_weights()
    assert all(np.array_equal(p, q) for p, q in zip(w[X.UNTRAINED[0]], again))
    assert not np.array_equal(w[X.UNTRAINED[0]][0], w[X.UNTRAINED[1]][0])
    assert [v.shape for v in again] == [v.shape for v in enc.get_weights()]
    e = X.pooled(X.make_encoder(X.UNTRAINED[0]), Z)
    assert e.shape == pre.shape and np.abs(e - pre).max() > 1e-2


def test_e3_contrasts_and_gate_arms_are_defined():
    cells = {c for _, a, b in X.E3_CONTRASTS for c in a + b}
    assert cells == {c for c, _, _ in X.CONTROL_CELLS} | {"HAND"} and len(X.UNTRAINED) == 5
    assert {f for _, f, _ in X.CONTROL_CELLS} == set(X.ENCODERS)
    assert set(D.STORED) < set(X.STORED) and len(X.STORED) == 11


def _mixed(n=500, seed=2):
    """Covariates (numeric, categorical, missing) and an activity block; returns A, Z, cat, y, tr, te, inner splits."""
    A, Z, y = _data(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    Z = np.column_stack([Z, rng.integers(0, 4, n).astype(float)])
    Z[rng.random(Z.shape) < 0.05] = np.nan
    tr, te = _split(n)
    return A, Z, [4], y, tr, te, C.inner_splits_for(y[tr], 5, CFG)


def test_two_penalties_solve_the_block_ridge_problem():
    A, Z, cat, y, tr, _, _ = _mixed()
    from pat_mm.models.tabular import make_lr_pipeline
    D_ = np.concatenate([Z, A], axis=1)[tr]
    pre = make_lr_pipeline(CFG, cat, D_.shape[1]).named_steps["pre"]
    raw = pre.fit_transform(D_)
    raw = raw.toarray() if hasattr(raw, "toarray") else raw
    Cc, ratio, act = 0.05, 16.0, slice(4, 4 + A.shape[1])                      # four numeric covariates come first
    np.testing.assert_allclose(raw[:, act].mean(0), 0, atol=1e-9)
    m = make_lr_pipeline(CFG, cat, D_.shape[1], C=Cc).named_steps["clf"].set_params(tol=1e-10).fit(X.weigh_activity(raw, pre, A.shape[1], ratio), y[tr])
    b = m.coef_[0].copy()
    b[act] *= np.sqrt(ratio)                                                   # coefficients on the original columns
    pen = np.full(len(b), 1 / Cc)
    pen[act] = 1 / (Cc * ratio)
    p = 1 / (1 + np.exp(-(raw @ b + m.intercept_[0])))
    np.testing.assert_allclose(raw.T @ (p - y[tr]) + pen * b, 0, atol=1e-3)    # stationary point of the two-penalty objective


def test_ratio_one_is_the_shared_penalty_and_choice_is_recorded():
    A, Z, cat, y, tr, te, isp = _mixed()
    f = lambda grids: X.fit_cell(Z, cat, "PAT_L", FakeProv(A, tr, te, isp, "PAT_L"), y, tr, te, CFG, 5, grids=grids)
    one, ref = f({"g": [(c, 1.0) for c in (0.01, 0.1)]})["g"], f({"g": [0.01, 0.1]})["g"]
    np.testing.assert_allclose(one[0], ref[0], atol=1e-12)
    res = f(X.BLOCK_GRID)
    row = X.pred_rows(res, 6, "PAT_L", 0, 0, te, y[te]).iloc[0]
    assert (row.selected_C, row.ratio) == res["block"][1] and res["block"][1] in X.BLOCK_GRID["block"]


@pytest.mark.parametrize("variant", X.RESIDUAL)
def test_residual_fit_matches_plan_c(variant):
    A, Z, cat, y, tr, te, isp = _mixed()
    for rep in ("HAND", "PAT_L"):
        pr = FakeProv(A, tr, te, isp, rep)
        ref, _ = C.c2_fit(pr, y, lambda rows: Z[rows], cat, variant, _cfg(X.GRIDS["published"]), 5)
        np.testing.assert_allclose(X.fit_residual(pr, y, Z, cat, variant, CFG, 5)["published"][0], ref, atol=1e-12)


def test_block_residual_and_metals_tables():
    fr = _frames(["HAND", "PAT_S", "PAT_L", "L2"])
    lab = lambda k, **kw: fr[k].assign(act=k, **kw)
    block = pd.concat([lab(k, grid="block", step=6, selected_C=0.01, ratio=4.0) for k in D.ACTS[1:]])
    auc, con, sel = X.evaluate_block(block, fr["L2"], 50)
    a = auc.set_index("cell").auroc
    assert con.d_auroc.iloc[2] == pytest.approx(a["L2 + PAT_L"] - a["L2"]) and len(con) == 4 and (sel.n_folds == 10).all()
    raw = pd.concat([lab(k, grid="wide", step=X.ALONE) for k in D.ACTS[1:]])
    res = pd.concat([fr[o].assign(act=k, step=v, grid="wide") for v in X.RESIDUAL for k, o in zip(D.ACTS[1:], ["PAT_S", "HAND", "L2"])])
    auc, chg, did = X.evaluate_residual(res, raw, 50)
    r = auc[auc.variant == "res_all"].set_index("cell").auroc
    want = (r["PAT_L|res_all"] - r["HAND|res_all"]) - (r["PAT_L|raw"] - r["HAND|raw"])
    assert did.did.iloc[0] == pytest.approx(want) and len(chg) == 6 and len(did) == 4
    one = fr["L2"][fr["L2"].repeat == 0]
    p = {k: np.random.default_rng(i).random(len(one)) for i, k in enumerate(["L2", "L2_HAND", "L2_nometal", "L2_HAND_nometal"])}
    m = X.evaluate_metals(p, one.seqn.to_numpy(), one.y.to_numpy(), 50).set_index("quantity").value
    assert m["change in increment (without minus with metals)"] == pytest.approx(
        (m["AUROC L2_HAND_nometal"] - m["AUROC L2_nometal"]) - (m["AUROC L2_HAND"] - m["AUROC L2"]))
