"""Tests for pat_mm/temporal.py (TV1, gate V4) and the TV1 label rule in scripts/17_temporal_eval.py."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pat_mm import temporal as T
from pat_mm.data import actigraphy as act
from pat_mm.paths import OUTPUTS, ROOT

TV1 = OUTPUTS / "temporal_2011_v1"


# ------------------------------------------------------------------ file mapping and harmonisation
def test_g_name_mapping():
    assert T.g_name("DEMO_H") == "DEMO_G"
    assert T.g_name("COT_H") == "COTNAL_G"
    assert T.g_name("INS_H") == "GLU_G"
    for h in ("DLQ_H", "SSSNFL_H", "PFAS_H"):
        assert T.g_name(h) is None
    with pytest.raises(ValueError):
        T.g_name("DEMO")


def test_mask_common_items_sets_copd_missing_without_mutating_input():
    mcq = pd.DataFrame({"SEQN": [1, 2], "MCQ160O": [1.0, 2.0], "MCQ160A": [1.0, 2.0]})
    out = T.mask_common_items({"MCQ_H": mcq})
    assert out["MCQ_H"]["MCQ160O"].isna().all()
    assert out["MCQ_H"]["MCQ160A"].tolist() == [1.0, 2.0]
    assert mcq["MCQ160O"].tolist() == [1.0, 2.0]


def test_mask_out_of_domain_masks_only_out_of_range_non_na_values():
    df = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "X": [1.0, 30.0, 999.0, 77.0, np.nan]})
    fc = {"na_sets": {"std": [77, 99]},
          "blocks": {"b": {"vars": [{"name": "x", "file": "F_H", "col": "X", "na": "std", "domain": {"range": [0, 25]}}]}}}
    out, rows = T.mask_out_of_domain({"F_H": df}, fc)
    got = out["F_H"]["X"].tolist()
    assert got[0] == 1.0 and np.isnan(got[1]) and np.isnan(got[2]) and got[3] == 77.0   # NA code left to builder
    assert rows[0]["n_masked"] == 2 and df["X"].tolist()[1] == 30.0                    # input untouched


# ------------------------------------------------------------------ D17 alignment rule
def _synthetic(n: int):
    rng = np.random.default_rng(0)
    wear = rng.integers(1, 5, size=(n, 7 * act.MIN_PER_DAY)).astype(np.int8)
    qc = np.zeros_like(wear)
    rows = []
    for i in range(n):
        wd = wear[i].reshape(7, act.MIN_PER_DAY)
        for j, d in enumerate(act.DAYS):
            c = [(wd[j] == k).sum() for k in (1, 2, 3, 4)]
            rows.append({"SEQN": i + 1, "PAXDAYD": d, "PAXMSTD": "0:00:00", "PAXWWMD": c[0], "PAXSWMD": c[1],
                         "PAXNWMD": c[2], "PAXUMD": c[3], "PAXTMD": 1440, "PAXVMD": 1440, "PAXQFD": 0})
    return {"seqn": np.arange(1, n + 1), "wear": wear, "qc": qc}, pd.DataFrame(rows)


def _nonwear_underflag(pax, seqn, day, k):
    """CDC flags k non-wear minutes that the minute copy does not flag (the D17 mechanism)."""
    m = (pax.SEQN == seqn) & (pax.PAXDAYD == day)
    pax.loc[m, "PAXNWMD"] -= k
    pax.loc[m, "PAXQFD"] = k
    pax.loc[m, "PAXVMD"] -= k


def test_d17_all_exact_passes():
    arr, pax = _synthetic(20)
    r = T.alignment_check_d17(arr, pax)
    assert r["d17_pass"] and r["days_unexplained"] == 0 and r["days_checked"] == 140


def test_d17_rate_above_threshold_fails_even_with_mechanism():
    arr, pax = _synthetic(20)
    _nonwear_underflag(pax, 3, 4, 3)                       # 1/140 days > 0.1%
    r = T.alignment_check_d17(arr, pax)
    assert r["days_unexplained"] == 1 and r["all_unexplained_d17_mechanism"] and not r["d17_pass"]


def test_d17_low_rate_with_mechanism_passes_and_other_cause_fails():
    arr, pax = _synthetic(150)                            # 1,050 days -> 1 day = 0.095%
    _nonwear_underflag(pax, 7, 5, 4)
    r = T.alignment_check_d17(arr, pax)
    assert r["days_unexplained"] == 1 and r["unexplained_count_crosscheck_ok"] and r["d17_pass"]
    m = (pax.SEQN == 7) & (pax.PAXDAYD == 5)
    pax.loc[m, "PAXQFD"] = 0                               # same excess, but CDC flagged nothing: not D17
    r = T.alignment_check_d17(arr, pax)
    assert r["days_unexplained"] == 1 and not r["all_unexplained_d17_mechanism"] and not r["d17_pass"]


def test_d17_strict_criteria_unchanged():
    arr, pax = _synthetic(150)
    pax.loc[0, "PAXMSTD"] = "0:01:00"
    assert not T.alignment_check_d17(arr, pax)["d17_pass"]
    arr, pax = _synthetic(150)
    assert not T.alignment_check_d17(arr, pax.iloc[1:])["d17_pass"]          # a day missing from PAXDAY


# ------------------------------------------------------------------ TV1 label rule (plan §5)
def _crit_label():
    src = (ROOT / "scripts" / "17_temporal_eval.py").read_text()
    mod = ast.parse(src)
    keep = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in ("crit_label", "label_class")
            or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LABEL_NONE_DECREASE" for t in n.targets)]
    from pat_mm import exploratory as E
    ns = {"E": E}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "17_temporal_eval.py", "exec"), ns)
    return ns["crit_label"], ns["label_class"], E


def test_tv1_label_rule_matches_plan():
    crit, cls, E = _crit_label()
    assert crit(1, 1) == E.LABEL_IMPROVE
    assert crit(1, 0) == crit(0, 1) == crit(1, -1) == crit(-1, 1) == E.LABEL_UNCERTAIN
    assert crit(0, 0) == crit(-1, 0) == crit(0, -1) == E.LABEL_NONE
    assert crit(-1, -1).startswith(E.LABEL_NONE) and "decrease" in crit(-1, -1)
    assert cls(crit(-1, -1)) == E.LABEL_NONE


# ------------------------------------------------------------------ built TV1 data (skipped when not built)
@pytest.mark.skipif(not (TV1 / "data" / "val").exists(), reason="TV1 data not built")
def test_built_tv1_data_masked_disjoint_and_combined_in_order():
    wk_h, wk_g = act.build_week_arrays(), T.week_arrays_2011(log=lambda *a: None)
    dev = T.load_dataset(TV1 / "data" / "dev", wk_h)
    val = T.load_dataset(TV1 / "data" / "val", wk_g)
    assert (val.labels.fillna(0) == 0).all().all()                                 # V2: masked on disk
    assert val.seqn.min() >= T.SEQN_2011[0] and val.seqn.max() <= T.SEQN_2011[1]
    assert dev.seqn.min() > T.SEQN_2011[1]
    assert dev.tab["comorbidity_n_answered"].max() <= 13                            # H1: COPD removed
    comb, true_val = T.combine(dev, val)
    assert np.array_equal(comb.seqn[:len(dev)], dev.seqn) and np.array_equal(comb.seqn[len(dev):], val.seqn)
    assert (comb.labels.iloc[len(dev):].fillna(0) == 0).all().all()
    with pytest.raises(ValueError):
        T.combine(dev, dev)                                                        # SEQN overlap refused
