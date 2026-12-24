"""Unit tests for plan D. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from pat_mm import exploratory as E
from pat_mm import exploratory_d as D
from pat_mm.config import load_config, load_features
from pat_mm.models.tabular import fit_predict_tabular
from tests.test_exploratory_c import CFG, FakeProv, _data, _split


def _blocks():
    blocks = {b: [v["name"] for v in spec["vars"]] for b, spec in load_features()["blocks"].items()}
    return blocks, [c for b in load_config()["block_sets"]["l2_blocks"] for c in blocks[b]]


def test_steps_are_nested_and_end_at_l2():
    blocks, l2 = _blocks()
    st = D.step_columns(blocks, l2)
    assert {s: len(c) for s, c in st.items()} == D.STEP_SIZES
    for s in range(2, 7):
        assert set(st[s - 1]) < set(st[s])
    assert st[6] == l2 and st[1] == blocks["demo"] and st[2] == blocks["demo"] + blocks["ses"]


def test_steps_reject_unknown_variable():
    blocks, l2 = _blocks()
    with pytest.raises(ValueError):
        D.step_columns(blocks, [c for c in l2 if c != "smoking_status"])


def test_fit_cell_matches_the_original_pipeline():
    X, Z, y = _data()
    tr, te = _split(len(y))
    from sklearn.model_selection import StratifiedKFold
    isp = list(StratifiedKFold(3, shuffle=True, random_state=5).split(np.zeros(len(tr)), y[tr]))
    full = np.concatenate([Z, X], axis=1)
    ref = fit_predict_tabular("lr", full[tr], y[tr], full[te], CFG, [], 5)
    for act in ("HAND", "PAT_L"):                    # both paths: plain slicing and per-scope inner features
        p, _ = D.fit_cell(Z, [], act, FakeProv(X, tr, te, isp, act), y, tr, te, CFG, 5)
        assert np.allclose(p, ref, atol=1e-12)
    p0, _ = D.fit_cell(Z, [], "none", None, y, tr, te, CFG, 5)
    assert np.allclose(p0, fit_predict_tabular("lr", Z[tr], y[tr], Z[te], CFG, [], 5), atol=1e-12)


def test_evaluate_matches_pairwise_contrast():
    rng = np.random.default_rng(0)
    n = 200
    y = (rng.random(n) < 0.3).astype(int)
    parts = []
    for r in range(2):
        fold = rng.permutation(n) % 5
        for s in (1, 6):
            for i, act in enumerate(D.ACTS):
                parts.append(pd.DataFrame({"step": s, "act": act, "repeat": r, "fold": fold, "seqn": np.arange(n), "y": y,
                                           "p_cal": 1 / (1 + np.exp(-(0.3 * i * y + rng.normal(size=n))))}))
    d = pd.concat(parts, ignore_index=True)
    auc, inc, ch = D.evaluate(d, n_boot=200, seed=3)
    assert len(auc) == 8 and len(inc) == 8 and len(ch) == 3
    pick = lambda act: d[(d.step == 6) & (d.act == act)].drop(columns=["step", "act"]).assign(p_raw=np.nan)
    c = E.contrast(pick("PAT_L"), pick("none"), n_boot=200, seed=3)
    row = inc[(inc.step == 6) & (inc.a == "PAT_L") & (inc.b == "none")].iloc[0]
    for k, v in {"d_auroc": "d_auroc", "lo": "d_auroc_lo", "hi": "d_auroc_hi", "cvt_p_approx": "cvt_p_approx"}.items():
        assert row[k] == pytest.approx(c[v], abs=1e-12)
    assert row.label == c["label"]
    g = lambda s: inc[(inc.step == s) & (inc.a == "HAND") & (inc.b == "none")].d_auroc.iloc[0]
    assert ch[ch.act == "HAND"].value.iloc[0] == pytest.approx(g(1) - g(6), abs=1e-12)
