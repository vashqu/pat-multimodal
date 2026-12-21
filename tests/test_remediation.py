"""Behavioral contracts added with the scientific remediation (WP1-WP6). Synthetic unless stated; real-artifact
checks skip only when the artifact is absent (none are absent in the acceptance environment)."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pat_mm import arms, metrics, provenance as pv, report, runner
from pat_mm.config import load_config
from pat_mm.data import actigraphy as act, features as F, labels as L
from pat_mm.data.dataset import Dataset, TaskView
from pat_mm.data.nhanes_io import snap_zeros
from pat_mm.paths import DATA_PROC, ROOT, WEIGHTS
from tests.conftest import make_synthetic_dataset

HAS_S = (WEIGHTS / "PAT-S_21k_weights.h5").exists()


# ====================================================================== WP2 data semantics
def test_sas_zero_snapping_tiny_positive_negative_and_nan():
    df = pd.DataFrame({"a": [5.397605346934028e-79, -5.397605346934028e-79, 0.0, np.nan, 1e-50, -2.0]})
    out = snap_zeros(df)["a"].to_numpy()
    assert out[0] == 0 and out[1] == 0 and out[2] == 0 and np.isnan(out[3]) and out[4] == 1e-50 and out[5] == -2


def test_medication_ascertainment_truth_table():
    drug = pd.DataFrame({"RXDDRGID": ["d1", "d2", "d3", "d4"], "RXDDRUG": ["SERTRALINE", "LORAZEPAM", "METFORMIN", "FLUOXETINE; OLANZAPINE"],
                         "RXDDCN1A": ["x", "x", "x", "x"], "RXDDCN1B": ["ANTIDEPRESSANTS", "BENZODIAZEPINES", "y", "ANTIDEPRESSANTS"]})
    rx = pd.DataFrame({"SEQN": [1, 1, 2, 2, 3, 4, 5, 6, 7],
                       "RXDUSE": [1, 1, 1, 1, 2, 1, 9, 1, 7],
                       "RXDDRGID": ["d1", "", "d3", "", "", "d3", "", "d4", ""]})
    out = L.medication_labels(rx, drug)
    # 1: known SSRI + unidentified drug -> positive for SSRI, unknown for benzo
    assert out.loc[1, "ssri_use"] == 1 and np.isnan(out.loc[1, "benzo_use"])
    # 2: known non-class drug + unidentified -> unknown for both classes
    assert np.isnan(out.loc[2, "ssri_use"]) and np.isnan(out.loc[2, "benzo_use"])
    assert out.loc[3, "ssri_use"] == 0 and out.loc[3, "benzo_use"] == 0        # explicit no medication
    assert out.loc[4, "ssri_use"] == 0 and out.loc[4, "rx_all_identified"] == 1  # all identified, none in class
    assert np.isnan(out.loc[5, "ssri_use"]) and np.isnan(out.loc[7, "benzo_use"])  # don't know / refused
    assert out.loc[6, "ssri_use"] == 1                                         # combination ingredient token
    leg = L.medication_labels(rx, drug, unknown_policy="negative")
    assert leg.loc[2, "ssri_use"] == 0 and leg.loc[1, "benzo_use"] == 0        # named legacy sensitivity


def test_medication_rejects_contradictory_rxduse():
    drug = pd.DataFrame({"RXDDRGID": ["d1"], "RXDDRUG": ["SERTRALINE"], "RXDDCN1A": ["x"]})
    rx = pd.DataFrame({"SEQN": [1, 1], "RXDUSE": [1, 2], "RXDDRGID": ["d1", ""]})
    with pytest.raises(ValueError):
        L.medication_labels(rx, drug)


def test_ssri_token_match_is_not_substring_of_other_drugs():
    drug = pd.DataFrame({"RXDDRGID": ["a", "b"], "RXDDRUG": ["ESCITALOPRAM", "DESVENLAFAXINE"], "RXDDCN1A": ["x", "x"]})
    m = L.drug_class_map(drug).set_index("RXDDRGID")
    assert m.loc["a", "is_ssri"] and not m.loc["b", "is_ssri"]


def _files_comorb(vals: dict):
    base = {"SEQN": [1]}
    files = {"MCQ_H": pd.DataFrame({**base, **{c: [vals.get(c, np.nan)] for f, c in F._COMORB if f == "MCQ_H"}}),
             "DIQ_H": pd.DataFrame({**base, "DIQ010": [vals.get("DIQ010", np.nan)]}),
             "BPQ_H": pd.DataFrame({**base, "BPQ020": [vals.get("BPQ020", np.nan)]})}
    return files


def test_comorbidity_count_has_denominator_and_borderline_is_not_yes():
    f = _files_comorb({"MCQ010": 1, "DIQ010": 3, "BPQ020": 2})
    assert F.comorbidity_count(f, {}).iloc[0] == 1 and F.comorbidity_n_answered(f, {}).iloc[0] == 2
    empty = _files_comorb({})
    assert np.isnan(F.comorbidity_count(empty, {}).iloc[0]) and np.isnan(F.comorbidity_n_answered(empty, {}).iloc[0])


def test_pfq_skip_logic_truth_table():
    letters = "ABCDEFGHIJKLMNOPQRST"
    rows = [  # SEQN, age, screens, items
        (1, 30, [2, 2, 2, 2, 2], [np.nan] * 20),      # screened "no" to all -> documented no limitation -> 0
        (2, 30, [1, 2, 2, 2, np.nan], [np.nan] * 20),  # screened yes but no items answered -> missing
        (3, 70, [2, 2, 2, 2, 2], [1, 2, 3, 4, 5, 7, 9] + [1] * 13),  # count codes 2-4 only
        (4, 10, [np.nan] * 5, [np.nan] * 20),          # ineligible -> missing
        (5, 30, [7, 2, 2, 2, 2], [np.nan] * 20),       # refusal is not a "no" -> missing
    ]
    pfq = pd.DataFrame([{"SEQN": s, **dict(zip(F.PFQ_SCREENS, sc)), **{f"PFQ061{l}": v for l, v in zip(letters, it)}}
                        for s, _, sc, it in rows])
    demo = pd.DataFrame({"SEQN": [r[0] for r in rows], "RIDAGEYR": [r[1] for r in rows]})
    out = F.pfq_n_difficulty({"PFQ_H": pfq, "DEMO_H": demo}, {})
    assert out.loc[1] == 0 and np.isnan(out.loc[2]) and out.loc[3] == 3 and np.isnan(out.loc[4]) and np.isnan(out.loc[5])


def test_domain_violation_stops_build_and_valid_extremes_survive():
    files = {"DEMO_H": pd.DataFrame({"SEQN": [1, 2], "X": [5.0, 999.0]})}
    cfg = {"na_sets": {}, "blocks": {"b": {"vars": [{"name": "x", "file": "DEMO_H", "col": "X", "domain": {"range": [0, 100]}}]}}}
    with pytest.raises(ValueError):
        F.build_tabular(files, cfg)
    cfg["blocks"]["b"]["vars"][0]["domain"] = {"range": [0, 2000]}         # 999 legitimately measured (e.g. RBC folate)
    t, _ = F.build_tabular(files, cfg)
    assert t.x.tolist() == [5.0, 999.0]


def test_survey_weights_same_name_must_agree():
    files = {"DEMO_H": pd.DataFrame({"SEQN": [1, 2], "SDMVSTRA": [1, 1], "SDMVPSU": [1, 2]}),
             "A": pd.DataFrame({"SEQN": [1, 2], "W": [10.0, 20.0]}), "B": pd.DataFrame({"SEQN": [1, 2], "W": [10.0, 21.0]})}
    cfg = {"survey": {"design": ["SDMVSTRA", "SDMVPSU"], "weights": [{"name": "W", "file": "A", "also_in": ["B"]}]}}
    with pytest.raises(ValueError):
        F.build_survey(files, cfg, pd.Index([1, 2], name="SEQN"))


@pytest.fixture(scope="module")
def real_ds():
    if not (DATA_PROC / "dataset" / "manifest.json").exists():
        pytest.skip("rebuilt dataset absent")
    from pat_mm.data.dataset import build_dataset
    return build_dataset(load_config(), log=lambda *a: None)


def test_rebuilt_dataset_persists_and_reloads_identically(real_ds):
    from pat_mm.data.dataset import build_dataset
    again = build_dataset(load_config(), log=lambda *a: None)
    assert again.content_digest() == real_ds.content_digest()
    man = pv.read_json(DATA_PROC / "dataset" / "manifest.json")
    for name, h in man["components_sha256"].items():
        assert pv.sha256_file(DATA_PROC / "dataset" / name) == h
    assert man["alignment_check"]["days_unexplained"] == 0 and man["alignment_check"]["days_not_starting_midnight"] == 0
    assert not any(man["eligibility_violations"].values())


def test_survey_fields_never_enter_predictor_tables(real_ds):
    design = {"SDMVSTRA", "SDMVPSU"} | {c for c in real_ds.survey.columns}
    assert not (design & set(real_ds.tab.columns)) and not (design & set(real_ds.act_feats.columns))
    assert {"WTMEC2YR", "WTINT2YR", "SDMVSTRA", "SDMVPSU", "WTSAF2YR", "WTSSNH2Y"} <= set(real_ds.survey.columns)
    assert real_ds.survey.WTMEC2YR.notna().all()
    full = pd.read_parquet(DATA_PROC / "dataset" / "survey_design_full.parquet")
    assert len(full) > len(real_ds) and full.index.is_unique


def test_real_unidentified_medication_adults_are_unknown(real_ds):
    lab = real_ds.labels
    changed = (lab.ssri_use_unknown_as_negative == 0) & lab.ssri_use.isna() & (real_ds.tab.age >= 18)
    assert changed.sum() == 47
    assert (lab.loc[changed, "n_unidentified"] > 0).all()


def test_real_primary_domain_features_ignore_invalid_minutes(real_ds):
    assert np.isnan(real_ds.act_x[(real_ds.act_wear == 3) | (real_ds.act_wear == 4) | (real_ds.act_wear == 0)]).all()
    f = real_ds.act_feats
    assert f.IS_obs.dropna().between(0, 1 + 1e-6).all() and (f.RA_mims.dropna().between(0, 1)).all()
    assert (f.M10_mims.dropna() >= f.L5_mims.dropna().reindex(f.M10_mims.dropna().index)).all()


def test_cohort_flow_is_published(real_ds):
    flow = pd.read_csv(DATA_PROC / "dataset" / "cohort_flow.csv")
    prim = flow[(flow.rule == "primary_qc") & (flow.task == "depression")].sort_values("step_order")
    assert prim.n.is_monotonic_decreasing and prim.n.iloc[-1] == TaskView(real_ds, "depression", load_config()["tasks"]["depression"]).__len__()


# ====================================================================== WP2 leakage guards
def _guard_ds():
    ds = make_synthetic_dataset(n=60)
    ds.sources = {"age": ["DEMO_H"], "male": ["DEMO_H"], "income": ["DEMO_H"], "lab": ["DPQ_H"], "cat": ["X_H"]}
    ds.tiers = {"demo": "A", "ses": "A", "labs": "B", "forbidden_blk": "B", "ovl": "overlap"}
    ds.blocks = dict(ds.blocks, ovl=["income"])
    return ds


def test_variable_level_source_guard_and_overlap_flags():
    ds = _guard_ds()
    tv = TaskView(ds, "depression", {"label": "depression", "forbidden_blocks": [], "forbidden_sources": ["DPQ_H"],
                                     "overlap_blocks": ["ovl"]})
    assert any("forbidden source" in v for v in tv.violations(["labs"]))           # derived source, renamed block
    assert any("flagged overlap" in v for v in tv.violations(["ovl"]))             # overlap requires a flagged arm
    assert tv.violations(["ovl"], overlap_flag=True) == []
    tv2 = TaskView(ds, "benzo", {"label": "benzo_use", "forbidden_blocks": [], "overlap_blocks": []})
    assert any("not a declared overlap" in v for v in tv2.violations(["ovl"], overlap_flag=True))


def test_fit_predict_fails_closed_on_forbidden_variable_injection():
    ds = _guard_ds(); cfg = load_config("smoke.yaml")
    tv = TaskView(ds, "depression", {"label": "depression", "forbidden_sources": ["DPQ_H"]})
    with pytest.raises(ValueError):
        arms.fit_predict(arms.ArmSpec("sneaky", ["demo", "labs"], "lr"), tv, arms.Context(ds, cfg), np.arange(40), np.arange(40, 60), 0)


def test_sleep_tasks_keep_function_only_and_phq_without_sleep_item_sensitivities():
    cfg = load_config()
    names = {a["name"] for a in cfg["arms"]}
    assert {"l2o_func__hgb", "l2o_sleep__hgb", "l2o_both__hgb", "l2p_phq8nosleep__hgb"} <= names
    for t in ("sleep_disorder", "sleep_abnormal"):
        assert "SLQ_H" in cfg["tasks"][t]["forbidden_sources"] and "phq8_nosleep" in cfg["tasks"][t]["overlap_blocks"]


# ====================================================================== WP3 actigraphy mathematics
def _feat(x, wear=None, qc=None):
    x = np.asarray(x, "float32")[None] if np.ndim(x) == 1 else np.asarray(x, "float32")
    wear = np.ones_like(x, "uint8") if wear is None else wear
    return act.handcrafted_features(x, wear, np.arange(len(x)), qc).iloc[0]


def test_constant_signal_rhythm_definitions():
    f = _feat(np.full(10080, 9.0))
    assert np.isnan(f.IS_obs) and np.isnan(f.IV_obs) and f.RA_mims == 0 and f.M10_mims == 9 and f.L5_mims == 9
    z = _feat(np.zeros(10080))
    assert np.isnan(z.RA_mims) and z.M10_mims == 0 and z.L5_mims == 0                # all-zero: RA undefined


def test_is_bounded_under_random_missingness_and_iv_complete_bound():
    rng = np.random.default_rng(3)
    for _ in range(25):
        x = rng.gamma(2, 3, 10080).astype("float32")
        x[rng.random(10080) < rng.uniform(0, .5)] = np.nan
        hh = rng.random((7, 24)) < .25
        x.reshape(7, 24, 60)[hh] = np.nan                                           # drop whole hours
        f = _feat(x)
        assert np.isnan(f.IS_obs) or 0 <= f.IS_obs <= 1 + 1e-9
        assert np.isnan(f.IV_obs) or f.IV_obs <= 4 * 168 / 167 + 1e-9 or f.IV_n_pairs < 167


def test_iv_never_bridges_gaps_and_periodic_replication_is_invariant():
    hourly = np.tile(np.sin(np.arange(24) / 24 * 2 * np.pi) + 2, 7)
    x = np.repeat(hourly, 60).astype("float32")
    f = _feat(x)
    assert f.IS_obs == pytest.approx(1, abs=1e-9) and f.IV_n_pairs == 167
    g = x.copy(); g.reshape(7, 24, 60)[3, 10] = np.nan                              # one missing hour
    fg = _feat(g)
    assert fg.IV_n_pairs == 165                                                     # both adjacent pairs dropped, not bridged
    # a huge value inside a masked (non-wear) minute range cannot change any feature
    w = np.ones(10080, "uint8"); w[3 * 1440 + 600: 3 * 1440 + 660] = 3
    h = x.copy(); h[3 * 1440 + 600: 3 * 1440 + 660] = 1e6
    a, b = _feat(np.where(w == 3, np.nan, x), w[None]), _feat(np.where(w == 3, np.nan, h), w[None])
    pd.testing.assert_series_equal(a, b)


def test_unknown_wear_and_qc_flagged_minutes_cannot_change_features():
    rng = np.random.default_rng(1)
    x = rng.gamma(2, 3, 10080).astype("float32"); w = np.ones(10080, "uint8"); w[::7] = 2
    q = np.zeros(10080, "uint8"); q[5000:5100] = 1; w[6000:6100] = 4
    base = _feat(x, w[None], q[None])
    y = x.copy(); y[5000:5100] = 1e5; y[6000:6100] = 1e5
    pert = _feat(y, w[None], q[None])
    pd.testing.assert_series_equal(base, pert)


def test_sleep_windows_wrap_midnight_and_ignore_week_wrap():
    w = np.ones(10080, "uint8")
    for d in range(6):
        s = d * 1440 + 1380; w[s:s + 480] = 2            # 23:00-07:00 each night
    w[:120] = 2                                          # early morning of day 2 is NOT a window (no wrapping)
    f = _feat(np.ones(10080), w[None])
    assert abs((f.sleep_centroid_mean_min - 179.5 + 720) % 1440 - 720) < 1e-6
    assert f.sleep_centroid_sd_min == pytest.approx(0, abs=1e-6) and f.sleep_n_eligible_windows == 6
    assert f.sleep_min_per_day == 480


def test_main_bout_merging_rules():
    s = np.zeros(1440, bool); v = np.ones(1440, bool); wake = np.ones(1440, bool)
    s[100:250] = True; s[270:400] = True                 # 20-min observed wake gap -> merged span 100..399
    wake[s] = False
    mid, span, smin = act._main_bout(s, v, wake)
    assert span == 300 and smin == 280 and mid == pytest.approx(249.5)
    v2 = v.copy(); v2[255] = False                       # an invalid minute inside the gap prevents merging
    assert np.isnan(act._main_bout(s, v2, wake & v2)[0])  # each piece < 180 sleep minutes -> no main bout


def test_window_coverage_rule_returns_nan_without_enough_days():
    x = np.full(10080, 3.0, "float32")
    x[2 * 1440:] = np.nan                                # only 2 valid days -> no minute has >= 3 contributing days
    f = _feat(x)
    assert np.isnan(f.M10_mims) and np.isnan(f.L5_mims) and f.M10_n_candidate_windows == 0


# ====================================================================== WP1 preprocessing, caches, resume
def test_pat_preprocessor_fit_rows_only_and_sample_independence():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 36)).astype("float32"); seqn = np.arange(20)
    p1 = act.fit_pat_preprocessor(x, np.arange(10), seqn=seqn)
    y = x.copy(); y[15] += 1e4
    p2 = act.fit_pat_preprocessor(y, np.arange(10), seqn=seqn)
    assert p1.params_digest == p2.params_digest
    assert_allclose(p1.transform(x[:3]), p1.transform(x)[:3], atol=0)
    with pytest.raises(ValueError):
        act.fit_pat_preprocessor(x, np.array([1, 1, 2]), seqn=seqn)


def test_embedding_cache_reuse_and_invalidation(tmp_path, monkeypatch):
    from pat_mm.models import pat_keras
    calls = []
    monkeypatch.setattr(pat_keras, "embed", lambda x, *a: (calls.append(1), np.tanh(x[:, :3]))[1])
    monkeypatch.setattr(pat_keras, "weights_digest", lambda *a: "w1")
    ds = make_synthetic_dataset(n=30); cfg = load_config("smoke.yaml")
    sc = arms.FitScope("t", 0, 0, "outer_fit", tuple(int(s) for s in ds.seqn[:20]))
    a = arms.Context(ds, cfg, tmp_path).embedding_for("S", sc, np.arange(30))
    b = arms.Context(ds, cfg, tmp_path).embedding_for("S", sc, np.arange(30))   # disk hit
    assert len(calls) == 1 and np.array_equal(a, b)
    monkeypatch.setattr(pat_keras, "weights_digest", lambda *a: "w2")          # changed weights -> recompute
    arms.Context(ds, cfg, tmp_path).embedding_for("S", sc, np.arange(30))
    sc2 = arms.FitScope("t", 0, 0, "outer_fit", tuple(int(s) for s in ds.seqn[1:21]))  # changed fit ids -> recompute
    arms.Context(ds, cfg, tmp_path).embedding_for("S", sc2, np.arange(30))
    assert len(calls) == 3


def test_scope_rejects_overlap_and_duplicates():
    ds = make_synthetic_dataset(n=30); tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    with pytest.raises(ValueError):
        arms.make_scope(tv, np.arange(10), exclude_task_rows=np.arange(5, 15))


def _runner_cfg():
    cfg = load_config("smoke.yaml")
    cfg["run"]["subsample"] = None
    cfg["cv"] = {"n_splits": 3, "repeats_light": 2, "repeats_heavy": 1, "stratify": True}
    cfg["tasks"] = {"benzo": {"label": "benzo_use", "min_age": 18}}
    cfg["block_sets"] = {"l2_blocks": ["demo", "ses", "labs"]}
    cfg["arms"] = [{"name": "l0_demo__lr", "blocks": ["demo"], "model": "lr"},
                   {"name": "l2_tab__hgb", "blocks": "@l2_blocks", "model": "hgb"}]
    cfg["schedule"] = [{"group": "light", "arms_matching": ["l"]}]
    return cfg


def _tree_digest(run):
    return {str(p.relative_to(run)): pv.sha256_file(p) for p in sorted(run.rglob("*"))
            if p.is_file() and "logs" not in p.parts}


def test_resume_fits_zero_models_and_preserves_checksums(tmp_path):
    cfg = _runner_cfg(); ds = make_synthetic_dataset()
    run = runner.run_experiment(cfg, "r", ds=ds, out_root=tmp_path)
    before = _tree_digest(run)
    assert pv.read_json(run / "run_status.json")["complete"]
    runner.run_experiment(cfg, "r", ds=ds, out_root=tmp_path)
    st = pv.read_json(run / "run_status.json")
    assert st["ran_this_call"] == 0 and st["complete"]
    after = _tree_digest(run); after.pop("run_status.json"); before.pop("run_status.json")
    assert before == after


def test_corrupt_or_partial_jobs_are_quarantined_and_rerun(tmp_path):
    cfg = _runner_cfg(); ds = make_synthetic_dataset()
    run = runner.run_experiment(cfg, "r", ds=ds, out_root=tmp_path)
    p = run / "preds" / "benzo" / "l0_demo__lr" / "r0_f0.parquet"
    p.write_bytes(p.read_bytes()[:50])                                  # truncated file, sidecar still present
    (run / "preds" / "benzo" / "l2_tab__hgb" / "r1_f2.done.json").unlink()  # missing completion sidecar
    runner.run_experiment(cfg, "r", ds=ds, out_root=tmp_path)
    st = pv.read_json(run / "run_status.json")
    assert st["ran_this_call"] == 2 and st["complete"] and any((run / "quarantine").rglob("*.parquet"))


def test_changed_science_is_rejected_before_any_mutation(tmp_path):
    cfg = _runner_cfg(); ds = make_synthetic_dataset()
    run = runner.run_experiment(cfg, "r", ds=ds, out_root=tmp_path)
    before = {str(p): pv.sha256_file(p) for p in run.rglob("*") if p.is_file()}
    for change in (lambda c: c["tabular"]["hgb"].update(max_depth=5), lambda c: c["cv"].update(n_splits=4)):
        c2 = deepcopy(cfg); change(c2)
        with pytest.raises(ValueError):
            runner.run_experiment(c2, "r", ds=ds, out_root=tmp_path)
    changed_ds = deepcopy(ds); changed_ds.tab.iloc[0, 2] += 1
    with pytest.raises(ValueError):
        runner.run_experiment(cfg, "r", ds=changed_ds, out_root=tmp_path)
    assert before == {str(p): pv.sha256_file(p) for p in run.rglob("*") if p.is_file()}
    c3 = deepcopy(cfg); c3["run"]["max_hours"] = 3; c3["run"]["resource_interval_s"] = 9   # non-science may change
    runner.run_experiment(c3, "r", ds=ds, out_root=tmp_path, dry_run=True)


def test_budget_stop_is_visibly_incomplete(tmp_path):
    cfg = _runner_cfg(); ds = make_synthetic_dataset()
    run = runner.run_experiment(cfg, "b", ds=ds, out_root=tmp_path, max_hours=0)
    st = pv.read_json(run / "run_status.json")
    assert not st["complete"] and st["budget_stop"] and st["remaining"] == st["planned"]


# ====================================================================== WP4 models, calibration, inference
def test_lr_inner_tuning_refits_whole_pipeline_and_unweighted_default():
    from pat_mm.models.tabular import make_lr
    cfg = load_config()
    gs = make_lr(cfg, [], 3)
    assert gs.estimator.named_steps["clf"].class_weight is None and "clf__C" in gs.param_grid


def test_hgb_nominal_recoding_invariance():
    from pat_mm.models.tabular import fit_predict_tabular
    rng = np.random.default_rng(0); n = 600
    cat = rng.integers(1, 6, n).astype(float); num = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(np.isin(cat, [2, 5]) * 1.5 - 1 + .5 * num)))).astype(int)
    cfg = load_config()
    X = np.column_stack([cat, num]); perm = {1: 4, 2: 1, 3: 5, 4: 2, 5: 3}
    X2 = np.column_stack([np.vectorize(perm.get)(cat).astype(float), num])
    p1 = fit_predict_tabular("hgb", X[:400], y[:400], X[400:], cfg, [0], 0)
    p2 = fit_predict_tabular("hgb", X2[:400], y[:400], X2[400:], cfg, [0], 0)
    assert_allclose(p1, p2, atol=1e-6)


def test_unseen_category_and_all_missing_inner_column_are_handled():
    from pat_mm.models.tabular import fit_predict_tabular
    rng = np.random.default_rng(1); n = 300
    X = np.column_stack([rng.integers(1, 3, n).astype(float), rng.normal(size=n), np.full(n, np.nan)])
    y = (rng.random(n) < .3).astype(int)
    Xte = X[:20].copy(); Xte[:, 0] = 9                                  # unseen category
    for model in ("lr", "hgb"):
        p = fit_predict_tabular(model, X, y, Xte, load_config(), [0], 0)
        assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_constant_risk_calibration_and_proper_scores():
    from pat_mm.models.tabular import fit_predict_tabular
    rng = np.random.default_rng(2); n = 4000
    X = rng.normal(size=(n, 3)); y = (rng.random(n) < .1).astype(int)       # features carry no signal
    info = {}
    p = fit_predict_tabular("lr", X[:3000], y[:3000], X[3000:], load_config(), [], 0, info=info)
    assert abs(p.mean() - y[:3000].mean()) < 2e-3 * 5 and abs(info["p_raw"].mean() - y[:3000].mean()) < 0.01
    pi = y[3000:].mean()
    assert metrics.brier(y[3000:], np.full(1000, pi)) == pytest.approx(pi * (1 - pi))


def test_compare_cv_carries_participants_across_repeats_and_folds():
    rng = np.random.default_rng(0); n = 200
    ids = np.arange(n); y = (rng.random(n) < .3).astype(int)
    rows = []
    for r in range(2):
        folds = rng.permutation(np.arange(n) % 4)
        for arm, noise in (("a", .8), ("b", 1.2)):
            s = 1 / (1 + np.exp(-(y * 1.0 + rng.normal(0, noise, n))))
            rows.append(pd.DataFrame({"arm": arm, "repeat": r, "fold": folds, "seqn": ids, "y": y, "p_cal": s, "p_raw": s}))
    d = pd.concat(rows)
    A, B = d[d.arm == "a"], d[d.arm == "b"]
    c = metrics.compare_cv(A, B, n_boot=300, seed=1)
    # point estimate equals the pair-weighted within-fold definition computed independently
    ref = []
    for r in range(2):
        g = A[A.repeat == r]; num = den = 0
        for f, h in g.groupby("fold"):
            n1, n0 = h.y.sum(), len(h) - h.y.sum()
            num += metrics.auroc(h.y, h.p_cal) * n1 * n0; den += n1 * n0
        ref.append(num / den)
    assert c["auroc_a"] == pytest.approx(np.mean(ref), abs=1e-12)
    same = metrics.compare_cv(A, A, n_boot=100)
    assert same["d_auroc"] == 0 and same["d_auroc_lo"] == 0 and same["d_auroc_hi"] == 0
    sw = metrics.compare_cv(B, A, n_boot=300, seed=1)
    assert_allclose([c["d_auroc"], c["d_auroc_lo"], c["d_auroc_hi"]], [-sw["d_auroc"], -sw["d_auroc_hi"], -sw["d_auroc_lo"]])


def test_holm_and_corrected_t():
    adj = metrics.holm([0.01, 0.02, 0.03, 0.5])
    assert_allclose(adj, [0.04, 0.06, 0.06, 0.5])
    t = metrics.corrected_repeated_cv_t(np.r_[0.01, 0.02, 0.0, 0.03, 0.01], n_train=800, n_test=200)
    naive_se = np.std([0.01, 0.02, 0.0, 0.03, 0.01], ddof=1) / np.sqrt(5)
    assert t["se"] > naive_se and t["lo"] < t["mean"] < t["hi"]


def test_weighted_auroc_formula_and_scale_invariance():
    rng = np.random.default_rng(5); y = rng.integers(0, 2, 300); p = np.round(rng.random(300), 2); w = rng.random(300) + .1
    pos, neg = np.flatnonzero(y), np.flatnonzero(1 - y)
    pair = (p[pos, None] > p[None, neg]) + .5 * (p[pos, None] == p[None, neg])
    ref = (pair * w[pos, None] * w[None, neg]).sum() / (w[pos].sum() * w[neg].sum())
    assert metrics.weighted_auroc_pairwise(y, p, w) == pytest.approx(ref, abs=1e-12)
    assert metrics.weighted_auroc_pairwise(y, p, 37 * w) == pytest.approx(ref, abs=1e-12)


def test_rao_wu_matches_linearization_variance_for_weighted_mean():
    rng = np.random.default_rng(7); rows = []
    for h in range(30):
        for j in (1, 2):
            m = rng.integers(20, 40); eff = rng.normal(0, .5)
            rows += [{"SDMVSTRA": h, "SDMVPSU": j, "W": rng.uniform(1, 3), "y": rng.normal(eff)} for _ in range(m)]
    d = pd.DataFrame(rows); d.index = pd.Index(np.arange(len(d)), name="SEQN")
    draw, w = metrics.rao_wu_replicates(d, d.index, "W")
    W = draw(np.random.default_rng(0), 4000)
    est = (W * d.y.to_numpy()).sum(1) / W.sum(1)
    mu = np.average(d.y, weights=d.W)
    z = d.assign(z=d.W * (d.y - mu) / d.W.sum()).groupby(["SDMVSTRA", "SDMVPSU"]).z.sum().unstack()
    lin_var = (2 / 1 * ((z[1] - z.mean(1)) ** 2 + (z[2] - z.mean(1)) ** 2)).sum()
    assert np.std(est) == pytest.approx(np.sqrt(lin_var), rel=0.1)


def test_rao_wu_rejects_singleton_strata():
    d = pd.DataFrame({"SDMVSTRA": [1, 1, 2], "SDMVPSU": [1, 2, 1], "W": [1., 1., 1.]}, index=pd.Index([1, 2, 3], name="SEQN"))
    with pytest.raises(ValueError):
        metrics.rao_wu_replicates(d, [1, 2, 3], "W")


def test_incomplete_repeat_is_not_reported_as_complete(tmp_path):
    for f in (0, 1):
        d = pd.DataFrame({"seqn": [10 + f, 20 + f], "y": [0, 1], "p": [.2, .7]})
        pth = tmp_path / "preds" / "t" / "a" / f"r0_f{f}.parquet"; pth.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(pth)
    df = report.load_preds(tmp_path, "t", "a")
    assert report.complete_repeats(df, 3) == [] and report.complete_repeats(df, 2) == [0]
    sm = {"t": {"n": 10, "folds": []}}
    assert report.complete_repeats(df, 2, sm, "t") == []                # coverage != expected participants


def test_sparse_subgroups_are_flagged_descriptive(tmp_path):
    rng = np.random.default_rng(0); n = 120
    ids = np.arange(n); y = (rng.random(n) < .12).astype(int)            # < 20 events in every stratum
    for arm in ("a", "b"):
        for f in range(2):
            m = ids % 2 == f
            pth = tmp_path / "preds" / "t" / arm / f"r0_f{f}.parquet"; pth.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"seqn": ids[m], "y": y[m], "p": rng.random(m.sum())}).to_parquet(pth)
    ds = SimpleDs(pd.DataFrame({"age": rng.integers(18, 80, n)}, index=pd.Index(ids, name="SEQN")))
    out = report.subgroup_table(tmp_path, ds, {"report": {"min_class_n": 20, "age_bands": [[18, 39], [40, 80]]}},
                                [("t", "a", "b")], n_boot=50, n_splits=2)
    assert out.status.str.startswith("descriptive").all() and (out.n > 0).all()


class SimpleDs:
    def __init__(self, tab):
        self.tab, self.avail, self.survey = tab, pd.DataFrame(index=tab.index), None


# ====================================================================== WP5 stacking and L5
def test_stacking_is_nested_and_outer_test_isolated(monkeypatch):
    from pat_mm.models import stacking
    ds = make_synthetic_dataset(n=240); cfg = load_config("smoke.yaml")
    cfg["arms"] = [{"name": "b1", "blocks": ["demo", "ses"], "model": "lr"}, {"name": "b2", "blocks": [], "act": "hand", "model": "hgb"},
                   {"name": "st", "blocks": [], "act": "stack", "bases": ["b1", "b2"], "model": "meta_lr"}]
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    seen = []
    orig = arms.fit_predict

    def spy(arm, task, ctx, tr, te, seed, **kw):
        seen.append((arm.name, set(task.seqn[tr]), set(task.seqn[te])))
        return orig(arm, task, ctx, tr, te, seed, **kw)

    monkeypatch.setattr(arms, "fit_predict", spy)
    from pat_mm.cv import make_folds, split
    tr, te = split(make_folds(tv.y, 3, 1, 0), 0, 0)
    st = arms.resolve_arms(cfg)[2]
    p, info = orig(st, tv, arms.Context(ds, cfg), tr, te, 0)
    test_ids = set(tv.seqn[te])
    inner = [s for s in seen if s[1] | s[2] <= set(tv.seqn[tr])]
    assert len(inner) == 6 and all(not (fit & test_ids) for _, fit, _ in seen)
    assert all(not (fit & pred) for _, fit, pred in seen)
    assert len(info["meta_coef"]) == 2 and np.isfinite(p).all()
    ds2 = deepcopy(ds); ds2.tab.loc[tv.seqn[te[0]], "income"] += 50          # perturb one outer-test participant
    q, _ = orig(st, TaskView(ds2, "benzo", {"label": "benzo_use"}), arms.Context(ds2, cfg), tr, te, 0)
    assert_allclose(p[1:], q[1:], atol=1e-10)


@pytest.mark.skipif(not HAS_S, reason="PAT-S weights absent")
def test_l5_stages_update_the_right_parameters_and_can_overfit():
    from pat_mm.models import pat_keras as pk
    cfg = {"batch_size": {"S": 8}, "val_fraction": .25, "selection_metric": "val_log_loss",
           "head_stage": {"lr": 1e-2, "max_epochs": 25, "patience": 25, "dropout": 0.0, "weight_decay": 0},
           "ft_stage": {"encoder_lrs": [1e-4], "head_lr": 1e-3, "clipnorm": 1., "warmup_epochs": 1, "decay_final_fraction": .5,
                        "max_epochs": 3, "min_epochs": 1, "patience": 3, "weight_decay": 0}}
    rng = np.random.default_rng(0); X = rng.standard_normal((32, 360)).astype("float32"); y = np.r_[np.ones(16), np.zeros(16)].astype(int)
    X[y == 1, :90] += 1.5
    clf = pk.StagedClassifier("S", cfg, input_size=360, seed=0)
    e0 = clf.encoder_weights()
    h = clf.train_head(clf.pooled(X), y)
    assert all(np.array_equal(a, b) for a, b in zip(e0, clf.encoder_weights()))      # head stage: encoder untouched
    assert h["history"][-1]["train_loss"] < h["history"][0]["train_loss"]
    z = clf.logits(X)
    assert np.std(z) > 0 and pk._auc(y, z) > 0.9                                       # tiny-subset overfit
    ft = clf.train_ft(X, y, enc_lr=1e-4, epochs=2)
    assert all(np.isfinite([r["grad_norm_mean"] for r in ft["history"]]))
    assert any(not np.array_equal(a, b) for a, b in zip(e0, clf.encoder_weights()))  # ft stage: encoder updated
    assert clf.param_counts()["encoder"] == 274720 and clf.param_counts()["head"] == 97


def test_lr_schedule_warmup_and_decay():
    from pat_mm.models.pat_keras import lr_factor
    assert lr_factor(0.5, 1, 30, .1) == pytest.approx(.5) and lr_factor(1, 1, 30, .1) == pytest.approx(1)
    assert lr_factor(30, 1, 30, .1) == pytest.approx(.1) and lr_factor(15.5, 1, 30, .1) == pytest.approx(.55)


@pytest.mark.skipif(not HAS_S, reason="PAT weights absent")
@pytest.mark.parametrize("size,heads,layers,patch,length", [("S", 6, 1, 18, 360), ("M", 12, 2, 18, 360),
                                                            ("L", 12, 4, 9, 360), ("S", 6, 1, 18, 10080)])
def test_encoder_parity_with_authors_definitions_all_sizes(size, heads, layers, patch, length):
    import ast
    tf = pytest.importorskip("tensorflow")
    from pat_mm.models import pat_keras as pk
    if not pk.weights_path(size).exists():
        pytest.skip(f"PAT-{size} weights absent")
    books = list(ROOT.glob("*Fine_tune_PAT*.ipynb"))
    if not books:
        pytest.skip("authors' notebook absent")
    src = next("".join(c["source"]) for c in json.loads(books[0].read_text())["cells"] if "def load_encoder_model(" in "".join(c["source"]))
    defs = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in {"TransformerBlock", "get_positional_embeddings", "load_encoder_model"}]
    ns = {"tf": tf, "layers": tf.keras.layers, "models": tf.keras.models, "Input": tf.keras.Input,
          "encoder_num_heads": heads, "encoder_ff_dim": 256, "encoder_rate": .1}
    exec(compile(ast.Module(body=defs, type_ignores=[]), "<authors>", "exec"), ns)
    ref = ns["load_encoder_model"](length, patch, 96, layers, str(pk.weights_path(size)))
    mine = pk.load_encoder(size, input_size=length, return_attention=True)
    x = np.random.default_rng(1).normal(size=(2, length)).astype("float32")
    x[:, length // 2:] = 0                                                           # zero-padded tail
    for a, b in zip(ref(x, training=False), mine(x, training=False), strict=True):
        assert_allclose(np.asarray(a), np.asarray(b), atol=2e-5, rtol=2e-5)


# ====================================================================== WP6 L7 behaviour
def _l7(n=24, wear=False, design=False, seed=0):
    from pat_mm.models import multimodal as mm
    rng = np.random.default_rng(seed)
    cols = ["a", "b", "c", "k1", "k2"]
    kinds = {"k1": "categorical", "k2": "categorical"}
    tab = np.column_stack([rng.normal(size=(n, 3)), rng.integers(1, 4, (n, 2))]).astype(float)
    tab[rng.random(tab.shape) < .3] = np.nan
    sch = mm.fit_token_schema(tab, cols, kinds, {"a": "x", "b": "x", "c": "y", "k1": "y", "k2": "z"}, np.arange(n // 2),
                              np.arange(n // 2), n_patches=6, n_design=2 if design else 0)
    cfg = mm.MultimodalConfig(wear_token=wear, design_token=design)
    m = mm.build_fusion_model(sch, cfg, seed)
    d = mm.tokenize_tabular(sch, tab, cols)
    d["pat"] = rng.normal(size=(n, 6, 96)).astype("float32"); d["pat_mask"] = np.ones(n, "float32")
    if wear:
        d["wear"] = rng.random((n, 5)).astype("float32")
    if design:
        d["design"] = rng.random((n, 2)).astype("float32")
    return mm, m, sch, cfg, d, tab, cols


def test_l7_modality_subsets_and_all_missing_are_finite():
    mm, m, sch, cfg, d, *_ = _l7()
    for patm, tabm in ((1, 0), (0, 1), (1, 1), (0, 0)):
        e = {k: v.copy() for k, v in d.items()}
        e["pat_mask"][:] = patm
        if not tabm:
            e["num_mask"][:] = 0; e["cat_mask"][:] = 0
        assert np.isfinite(m(e, training=False).numpy()).all()


def test_l7_masked_values_have_exactly_zero_effect_on_output_and_gradient():
    import tensorflow as tf
    mm, m, sch, cfg, d, *_ = _l7()
    e = {k: v.copy() for k, v in d.items()}
    e["pat_mask"][3] = 0; e["pat"][3] = 1e30
    i = np.argwhere(e["num_mask"] == 0)[0]; e["num"][tuple(i)] = np.nan
    j = np.argwhere(e["cat_mask"] == 0)
    if len(j):
        e["cat"][tuple(j[0])] = 999999
    f = {k: v.copy() for k, v in d.items()}; f["pat_mask"][3] = 0; f["num"][tuple(i)] = 0
    if len(j):
        f["cat"][tuple(j[0])] = 0
    assert np.array_equal(m(e, training=False).numpy(), m(f, training=False).numpy())
    x = tf.Variable(np.nan_to_num(e["num"])); e2 = dict(e, num=x)
    with tf.GradientTape() as tape:
        out = tf.reduce_sum(m(e2, training=False))
    g = tape.gradient(out, x).numpy()
    assert g[tuple(i)] == 0


def test_l7_sample_independence_and_dropout_only_in_training():
    mm, m, sch, cfg, d, *_ = _l7()
    z = m(d, training=False).numpy().ravel()
    e = {k: v.copy() for k, v in d.items()}; e["pat"][0] += 50; e["num"][0] = 3
    z2 = m(e, training=False).numpy().ravel()
    assert np.array_equal(z[1:], z2[1:])
    one = m({k: v[5:6] for k, v in d.items()}, training=False).numpy().ravel()[0]
    assert abs(one - z[5]) < 1e-5
    assert np.array_equal(m(d, training=False).numpy(), m(d, training=False).numpy())
    keep = m._block_keep(64, True).numpy()
    assert 0 < keep.mean() < 1                                                   # dropout active in training only
    assert (m._block_keep(64, False).numpy() == 1).all()
    _, m2, *_ = _l7(seed=0)
    _, m3, *_ = _l7(seed=0)
    assert np.array_equal(m2._block_keep(16, True).numpy(), m3._block_keep(16, True).numpy())   # reproducible


def test_l7_tokenizer_is_train_only_and_handles_unseen_categories():
    from pat_mm.models import multimodal as mm
    tab = np.array([[1., 1.], [2., 2.], [3., 1.], [1000., 3.]])
    s1 = mm.fit_token_schema(tab, ["a", "k"], {"k": "categorical"}, {"a": "x", "k": "x"}, np.arange(3), np.arange(3), 0)
    tab2 = tab.copy(); tab2[3] = [-5e6, 7.]
    s2 = mm.fit_token_schema(tab2, ["a", "k"], {"k": "categorical"}, {"a": "x", "k": "x"}, np.arange(3), np.arange(3), 0)
    assert s1.to_json() == s2.to_json() and s1.vocab["k"] == [1.0, 2.0]
    t = mm.tokenize_tabular(s1, tab2, ["a", "k"])
    assert t["cat"][3, 0] == s1.cat_offsets[0] and t["cat_mask"][3, 0] == 1       # unseen -> variable's unknown id


def test_l7_serialization_round_trip(tmp_path):
    mm, m, sch, cfg, d, *_ = _l7(wear=True, design=True)
    z = m(d, training=False).numpy()
    man = mm.save_l7(tmp_path / "ck", m, sch, cfg, {})
    pred = mm.load_l7(tmp_path / "ck")
    m2, sch2 = pred.fusion, pred.schema
    assert np.array_equal(z, m2(d, training=False).numpy()) and sch2.to_json() == sch.to_json()
    assert man["trainable_params"] == mm.count_trainable(m)
    assert man["format"] == mm.CKPT_FORMAT and not man["reconstructable"]   # no scaler/calibrator supplied


def test_l7_parameter_budget_with_full_l2_schema():
    from pat_mm.models import multimodal as mm
    rng = np.random.default_rng(0)
    cols = [f"v{i}" for i in range(50)] + [f"c{i}" for i in range(6)]
    tab = np.column_stack([rng.normal(size=(50, 50)), rng.integers(1, 7, (50, 6))]).astype(float)
    sch = mm.fit_token_schema(tab, cols, {c: "categorical" for c in cols if c.startswith("c")}, {c: f"b{i % 15}" for i, c in enumerate(cols)},
                              np.arange(50), np.arange(50), n_patches=560)
    m = mm.build_fusion_model(sch, mm.MultimodalConfig())
    m(mm.example_inputs(sch, 2), training=False)
    assert mm.count_trainable(m) <= 200_000


def test_masked_reconstruction_index_expansion_selects_whole_patches_per_row():
    import tensorflow as tf
    from pat_mm.models import multimodal as mm
    pm = np.array([[0, 0, 1, 0], [0, 1, 0, 0]], bool)
    mins = mm.expand_patch_mask(pm, 3)
    assert mins.shape == (2, 12) and mins[0, 6:9].all() and mins[1, 3:6].all() and mins.sum() == 6
    vals = tf.constant(np.arange(8, dtype="float32").reshape(2, 4))
    got, idx = mm.masked_token_gather(vals, pm.astype("float32"))
    assert got.numpy().tolist() == [2.0, 5.0] and idx.numpy().tolist() == [[0, 2], [1, 1]]


@pytest.mark.skipif(not HAS_S, reason="PAT-S weights absent")
def test_lora_zero_update_trainable_groups_and_frozen_base():
    import tensorflow as tf
    from pat_mm.models import multimodal as mm
    from pat_mm.models import pat_keras as pk
    rng = np.random.default_rng(0)
    sch = mm.fit_token_schema(rng.normal(size=(8, 2)), ["a", "b"], {}, {"a": "x", "b": "x"}, np.arange(8), np.arange(8), n_patches=2)
    cfg = mm.MultimodalConfig()
    fusion = mm.build_fusion_model(sch, cfg)
    X = rng.normal(size=(4, 36)).astype("float32")
    tok = pk.embed_tokens(X, "S", input_size=36)
    d = mm.tokenize_tabular(sch, rng.normal(size=(4, 2)), ["a", "b"]); d["pat_mask"] = np.ones(4, "float32")
    z0 = fusion(dict(d, pat=tok), training=False).numpy()
    lm, enc, lv = mm.build_lora_model(fusion, sch, cfg, "S", "21k", 36)
    zl = lm(dict(d, minutes=X), training=False).numpy()
    assert_allclose(z0, zl, atol=1e-5)                                             # zero-initialised update
    assert sum(int(np.prod(v.shape)) for v in lv) <= 50_000 and all("lora" in v.path for v in enc.trainable_variables)
    before = [w.copy() for w in enc.get_weights()]
    opt = tf.keras.optimizers.Adam(1e-2)
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(lm(dict(d, minutes=X), training=True) ** 2)
    g = tape.gradient(loss, lv)
    assert any(float(tf.reduce_max(tf.abs(gg))) > 0 for gg in g if gg is not None)
    opt.apply_gradients(zip(g, lv))
    names = [v.path for v in enc.weights]
    for n_, a, b in zip(names, before, enc.get_weights()):
        if "lora" not in n_:
            assert np.array_equal(a, b), n_


@pytest.mark.skipif(not HAS_S, reason="PAT-S weights absent")
def test_l7_end_to_end_fit_predict_is_scoped_and_reports_removal(tmp_path):
    ds = make_synthetic_dataset(n=120); ds.act_x = ds.act_x[:, :36].copy(); ds.act_wear = ds.act_wear[:, :36].copy()
    cfg = load_config("smoke.yaml"); cfg["pat"]["input_size"] = 36
    cfg["block_sets"] = {"l2_blocks": ["demo", "ses", "labs"]}
    cfg["multimodal"].update(max_epochs=1, min_epochs=1, test_time_removal=["act", "labs"])
    arm = arms.ArmSpec("l7", ["demo", "ses", "labs"], "l7", act="multimodal")
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    ctx = arms.Context(ds, cfg, tmp_path / "emb")
    p, info = arms.fit_predict(arm, tv, ctx, np.arange(90), np.arange(90, 120), 0)
    assert p.shape == (30,) and np.isfinite(p).all() and info["trainable_params"] <= 200_000
    assert set(info["test_time_removal"]) == {"act", "labs"} and info["inner_scope"]["n_fit"] < 90


def _bout_week(gap_code, qc_flag=False):
    w = np.ones(10080, "uint8"); q = np.zeros(10080, "uint8")
    for d in range(6):
        s = d * 1440 + 1380
        w[s:s + 200] = 2; w[s + 200:s + 220] = gap_code; w[s + 220:s + 420] = 2
        if qc_flag:
            q[s + 200:s + 220] = 1
    x = np.where(np.isin(w, (1, 2)), 1.0, np.nan).astype("float32")
    return _feat(x, w[None], q[None])


def test_main_bout_strict_vs_bridged_unknown_state_sensitivity():
    """PAXPREDM 4 = state undetermined. Bridged (primary, assumption) merges across a short QC-clean code-4 gap; the
    named strict sensitivity does not; neither ever counts code-4 minutes as sleep or bridges non-wear/QC-flagged."""
    f = _bout_week(4)
    S = act.STRICT_SUFFIX
    assert f.sleep_mainbout_span_min == 420 and f.sleep_mainbout_sleep_min == 400 and f.sleep_mainbout_unknown_min == 20
    assert f["sleep_mainbout_span_min" + S] == 200 and f["sleep_mainbout_sleep_min" + S] == 200
    assert f["sleep_mainbout_unknown_min" + S] == 0 and f["sleep_mainbout_n_windows" + S] == 6
    assert f.sleep_min_per_day == 400                                     # unknown minutes never counted as sleep
    w = _bout_week(1)                                                     # observed wake gap: both rules bridge
    assert w.sleep_mainbout_span_min == w["sleep_mainbout_span_min" + S] == 420 and w.sleep_mainbout_unknown_min == 0
    for g in (_bout_week(3), _bout_week(4, qc_flag=True)):
        assert g.sleep_mainbout_span_min == g["sleep_mainbout_span_min" + S] == 200
    prim, strict = act.ACT_FEATURE_SETS["primary"], act.ACT_FEATURE_SETS["strict_sleep_bridge"]
    assert len(prim) == len(strict) and [c for c in strict if c not in prim] == [
        c + S for c in prim if c.startswith("sleep_mainbout_")] and all(c in f.index for c in strict)
    with pytest.raises(ValueError):
        act.sleep_window_features(np.ones((1, 10080), "float32"), np.ones((1, 10080), "uint8"), bridge_rule="loose")


def test_main_bout_bridges_unknown_state_but_not_nonwear_or_qc_flagged():
    def week(gap_code, qc_flag=False):
        w = np.ones(10080, "uint8"); q = np.zeros(10080, "uint8")
        for d in range(6):
            s = d * 1440 + 1380
            w[s:s + 200] = 2; w[s + 200:s + 220] = gap_code; w[s + 220:s + 420] = 2
            if qc_flag:
                q[s + 200:s + 220] = 1
        x = np.where(np.isin(w, (1, 2)), 1.0, np.nan).astype("float32")
        return _feat(x, w[None], q[None])
    f = week(4)                                            # 20 QC-clean undetermined-state minutes: bridged (assumption)
    assert f.sleep_mainbout_n_windows == 6 and f.sleep_mainbout_span_min == 420 and f.sleep_mainbout_sleep_min == 400
    for g in (week(3), week(4, qc_flag=True)):             # non-wear or QC-flagged gap: never bridged
        assert g.sleep_mainbout_span_min == 200 and g.sleep_mainbout_sleep_min == 200


@pytest.mark.skipif(not HAS_S, reason="PAT-S weights absent")
def test_l7_lora_arm_starts_from_frozen_fusion_with_real_tokens(tmp_path):
    """Regression (found in smoke): the LoRA arm's frozen stage must see real PAT tokens, and the zero-initialised
    LoRA model must reproduce it exactly before adaptation (the pipeline fails closed otherwise)."""
    ds = make_synthetic_dataset(n=120); ds.act_x = ds.act_x[:, :36].copy(); ds.act_wear = ds.act_wear[:, :36].copy()
    cfg = load_config("smoke.yaml"); cfg["pat"]["input_size"] = 36
    cfg["multimodal"].update(max_epochs=1, min_epochs=1, test_time_removal=[])
    cfg["multimodal"]["lora"].update(max_epochs=1)
    arm = arms.ArmSpec("l7lora", ["demo", "ses", "labs"], "l7", act="multimodal", options={"pat_mode": "lora"})
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    p, info = arms.fit_predict(arm, tv, arms.Context(ds, cfg, tmp_path / "emb"), np.arange(90), np.arange(90, 120), 0)
    assert info["lora_zero_update_max_abs_diff"] < 1e-4 and info["frozen_pat_weights_changed"] == []
    assert np.isfinite(p).all()


def test_task_subset_sessions_share_one_manifest(tmp_path):
    cfg = _runner_cfg(); cfg["tasks"]["depression"] = {"label": "depression", "min_age": 18}
    ds = make_synthetic_dataset()
    runner.run_experiment(cfg, "sub", ds=ds, out_root=tmp_path, tasks=["benzo"])
    run = runner.run_experiment(cfg, "sub", ds=ds, out_root=tmp_path, tasks=["depression"], arm_names=["l0_demo__lr"])
    st = pv.read_json(run / "run_status.json")
    assert st["ran_this_call"] == 6 and not st["complete"]          # l2_tab__hgb on depression still pending
    runner.run_experiment(cfg, "sub", ds=ds, out_root=tmp_path)
    assert pv.read_json(run / "run_status.json")["complete"]


# ====================================================================== follow-up review: L7 checkpoints (F1)
def _l7_trained(tmp_path, mode):
    import glob
    ds = make_synthetic_dataset(n=120); ds.act_x = ds.act_x[:, :36].copy(); ds.act_wear = ds.act_wear[:, :36].copy()
    cfg = load_config("smoke.yaml"); cfg["pat"]["input_size"] = 36
    cfg["multimodal"].update(max_epochs=2, min_epochs=1, test_time_removal=[])
    cfg["multimodal"]["lora"].update(max_epochs=2, lr_lora=1e-2)        # large enough to move the adapter measurably
    arm = arms.ArmSpec("l7x", ["demo", "ses", "labs"], "l7", act="multimodal", options={"pat_mode": mode})
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    ctx = arms.Context(ds, cfg, tmp_path / "emb"); ctx.artifact_dir = tmp_path / "ck"
    te = np.arange(90, 120)
    p, info = arms.fit_predict(arm, tv, ctx, np.arange(90), te, 0)
    (man_path,) = glob.glob(str(tmp_path / "ck" / "*.manifest.json"))
    prefix = Path(man_path[: -len(".manifest.json")])
    raw = {"tab": tv.tab_matrix(info["checkpoint"]["inference"]["columns"])[te], "minutes": ctx._masked(tv.rows[te])}
    return p, info, prefix, raw


@pytest.mark.skipif(not HAS_S, reason="PAT-S weights absent")
@pytest.mark.parametrize("mode", ["lora", "frozen"])
def test_l7_trained_checkpoint_round_trip_reproduces_predictions(tmp_path, mode):
    """Save the TRAINED predictor, release it, rebuild from disk and reproduce raw logits and calibrated probabilities
    on the held-out fold from raw inputs. Tolerance: float32 forward passes of identical ops/weights; frozen tokens are
    recomputed with a different batch size than the training-time cache, so 1e-5 absolute on probabilities."""
    import gc
    import shutil
    import keras
    from pat_mm.models import multimodal as mm
    from pat_mm.models import pat_keras as pk
    p_cal, info, prefix, raw = _l7_trained(tmp_path, mode)
    man = info["checkpoint"]
    assert man["format"] == mm.CKPT_FORMAT and man["reconstructable"] and man["pat_mode"] == mode
    if mode == "lora":
        assert man["adapter"]["n_params"] == info["lora_params"] and man["adapter"]["max_abs_b"] > 1e-4  # adapter moved off 0
        assert info["frozen_pat_weights_changed"] == []
    keras.backend.clear_session(); gc.collect()                                     # original model released
    pred = mm.load_l7(prefix, expect={"pat_mode": mode})
    z, p_raw, p2 = pred.predict_raw(raw["tab"], raw["minutes"])
    assert_allclose(p_raw, info["p_raw"], atol=1e-5, rtol=0)
    assert_allclose(p2, p_cal, atol=1e-5, rtol=0)
    if mode == "lora":                                    # the restored adapter is what makes the prediction
        for v in pred.lora_vars:
            if v.path.endswith("_b"):
                v.assign(np.zeros(v.shape, "float32"))
        z0 = pred.predict_logits(pred.model_inputs(raw["tab"], raw["minutes"]))
        assert np.max(np.abs(z0 - z)) > 1e-4
    # incompatible configuration / identity
    with pytest.raises(ValueError):
        mm.load_l7(prefix, expect={"pat_mode": "lora" if mode == "frozen" else "frozen"})
    with pytest.raises(ValueError):
        mm.load_l7(prefix, expect={"d_model": 128})
    orig = pk.weights_digest
    try:
        pk.weights_digest = lambda *a, **k: "0" * 64
        with pytest.raises(ValueError, match="base PAT weights changed"):
            mm.load_l7(prefix)
    finally:
        pk.weights_digest = orig
    # corrupted component -> checksum failure
    bad = tmp_path / "bad"; shutil.copytree(prefix.parent, bad)
    comp = man["files"]["lora_adapter" if mode == "lora" else "fusion"]["name"]
    b = bytearray((bad / comp).read_bytes()); b[len(b) // 2] ^= 0xFF; (bad / comp).write_bytes(bytes(b))
    with pytest.raises(ValueError, match="checksum"):
        mm.load_l7(bad / prefix.name)


def test_legacy_lora_checkpoint_is_refused_as_incomplete(tmp_path):
    from pat_mm.models import multimodal as mm
    pv.atomic_write_json(tmp_path / "old.manifest.json", {"weights_sha256": "x", "schema_sha256": "y", "trainable_params": 1})
    pv.atomic_write_json(tmp_path / "old.config.json", {"pat_mode": "lora"})
    with pytest.raises(mm.IncompleteCheckpointError, match="cannot be recovered"):
        mm.load_l7(tmp_path / "old")
    real = ROOT / "outputs/scientific_smoke_v5/checkpoints/depression__l7_mm_S_lora__r0_f0"
    if Path(str(real) + ".manifest.json").exists():                  # the historical artifact itself (read-only)
        with pytest.raises(mm.IncompleteCheckpointError):
            mm.verify_l7_checkpoint(real)


# ====================================================================== follow-up review: inference / reporting (F2-F4)
def _wp(root, task, arm, rep, fold, seqn, y, p):
    pth = Path(root) / "preds" / task / arm / f"r{rep}_f{fold}.parquet"; pth.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"seqn": np.asarray(seqn), "y": np.asarray(y, int), "p_raw": np.asarray(p, float),
                  "p_cal": np.asarray(p, float)}).to_parquet(pth)


@pytest.mark.parametrize("diffs,ntr,nte,status", [
    (np.zeros(5), 80, 20, "undefined:all_zero_differences"),
    (np.full(5, 0.02), 80, 20, "undefined:zero_variance"),
    (np.array([0.1]), 80, 20, "undefined:insufficient_finite"),
    (np.array([0.1, np.nan, np.inf]), 80, 20, "undefined:insufficient_finite"),
    (np.array([0.01, 0.03, 0.02]), 0, 20, "undefined:invalid_sample_sizes"),
    (np.array([0.01, 0.03, 0.02]), 80, np.nan, "undefined:invalid_sample_sizes"),
    (np.array([0.01, 0.03, 0.02]), -5, 20, "undefined:invalid_sample_sizes"),
])
def test_corrected_t_degenerate_inputs_never_imply_significance(diffs, ntr, nte, status):
    r = metrics.corrected_repeated_cv_t(diffs, n_train=ntr, n_test=nte)
    assert r["status"] == status
    assert not (r["p_approx"] < 0.05)                      # NaN or >= 0.05: never "significant"
    if status == "undefined:all_zero_differences":
        assert r["p_approx"] == 1.0 and r["lo"] == r["hi"] == r["mean"] == 0
    else:
        assert np.isnan(r["p_approx"]) and np.isnan(r["lo"]) and np.isnan(r["hi"])


def test_corrected_t_regular_case_and_nonfinite_drop_count():
    r = metrics.corrected_repeated_cv_t(np.r_[0.01, 0.02, np.nan, 0.03, 0.01], n_train=800, n_test=200)
    assert r["status"] == "ok" and r["n_fold_diffs"] == 4 and r["n_nonfinite_dropped"] == 1 and 0 < r["p_approx"] < 1


def test_contrast_report_propagates_undefined_corrected_t_for_identical_models(tmp_path):
    rng = np.random.default_rng(0); ids = np.arange(200); y = (rng.random(200) < .3).astype(int); p = rng.random(200)
    for arm in ("a", "b"):
        for f in range(5):
            m = ids % 5 == f
            _wp(tmp_path, "t", arm, 0, f, ids[m], y[m], p[m])
    cfg = {"cv": {"n_splits": 5}, "comparisons": {"primary_task": "t", "contrasts": [{"id": "C1", "a": "a", "b": "b"}]}}
    con = report.contrast_table(tmp_path, cfg, n_boot=50, n_splits=5)
    row = con[con.contrast == "C1"].iloc[0]
    assert row.cvt_status == "undefined:all_zero_differences" and row.cvt_p_approx == 1.0 and row.d_auroc == 0


def test_bagged_counterexample_metric_and_contrast_share_one_estimand(tmp_path):
    """Follow-up review counterexample: bagged AUROC 1.0 vs reference 0.5 must give d = 0.5 (not repeat-wise 0.25)."""
    y = [0, 0, 1, 1]
    for r, p in enumerate(([.6, .1, .9, .4], [.1, .6, .4, .9])):
        _wp(tmp_path, "task", "a", r, 0, [1, 2, 3, 4], y, p)
        _wp(tmp_path, "task", "ref", r, 0, [1, 2, 3, 4], y, [.5] * 4)
    lad = report.ladder_table(tmp_path, ["task"], "ref", n_boot=200, n_splits=1, estimand="bagged").set_index("arm")
    a, ref = lad.loc["a"], lad.loc["ref"]
    pbar = np.array([.35, .35, .65, .65])
    assert a.auroc == 1.0 and ref.auroc == 0.5 and a.d_auroc_vs_ref == pytest.approx(0.5) and a.d_estimand == "bagged"
    assert a.d_lo == pytest.approx(0.5) and a.d_hi == pytest.approx(0.5)     # every resample: 1.0 vs 0.5
    assert a.auprc == pytest.approx(metrics.auprc(y, pbar)) and a.brier == pytest.approx(metrics.brier(y, pbar))
    assert a.log_loss == pytest.approx(metrics.log_loss(y, pbar))
    assert a.d_brier_vs_ref == pytest.approx(metrics.brier(y, pbar) - 0.25)
    assert a.mean_prediction == pytest.approx(pbar.mean())
    assert a.repeatwise_auprc_pooled != a.auprc                                  # procedure metric kept, separately labelled
    da, dr = report.load_preds(tmp_path, "task", "a"), report.load_preds(tmp_path, "task", "ref")
    assert metrics.compare_cv(da, dr, estimand="pooled", n_boot=10)["d_auroc"] == pytest.approx(0.25)  # separate estimand


def test_bagged_requires_one_prediction_per_participant_per_repeat():
    d = pd.DataFrame({"seqn": [1, 2, 3, 4, 1, 2, 3], "y": [0, 0, 1, 1, 0, 0, 1], "p_cal": [.1, .2, .8, .9, .1, .2, .8],
                      "repeat": [0] * 4 + [1] * 3, "fold": [0] * 7})
    with pytest.raises(ValueError, match="bagged"):
        metrics.aggregate_cv(d, estimand="bagged")
    with pytest.raises(ValueError, match="bagged"):
        report.bag_predictions(d)


def _addon_fixture(tmp_path):
    rng = np.random.default_rng(1); n = 400; ids = np.arange(1, n + 1)
    y = (rng.random(n) < .3).astype(int)
    klotho = ids % 2 == 0                     # 200 observed -> estimable
    nfl = ids % 10 == 0                       # 40 observed -> sparse
    base = np.clip(.3 + .25 * y + rng.normal(0, .2, n), .01, .99)
    plus = np.clip(base + .3 * y * klotho - .1 * (1 - y) * klotho + rng.normal(0, .01, n) * klotho, .01, .99)
    for f in range(2):
        m = ids % 2 == f
        for arm, p in (("l2_tab__hgb", base), ("l8_klotho__hgb", plus), ("l7_mm_S", base), ("l8_l7_klotho", plus),
                       ("l7_mm_S_nodrop", base), ("l8_nfl__hgb", base + 0)):
            _wp(tmp_path, "depression", arm, 0, f, ids[m], y[m], p[m])
    cfg = {"cv": {"n_splits": 2}, "report": {"min_class_n": 20}, "block_sets": {},
           "arms": [{"name": "l2_tab__hgb", "blocks": ["demo"], "model": "hgb"},
                    {"name": "l8_klotho__hgb", "blocks": ["demo", "tierC_klotho"], "model": "hgb"},
                    {"name": "l8_nfl__hgb", "blocks": ["demo", "tierC_nfl"], "model": "hgb"},
                    {"name": "l8_pfas__hgb", "blocks": ["demo", "tierC_pfas"], "model": "hgb"},     # configured, never run
                    {"name": "l7_mm_S", "blocks": ["demo"], "act": "multimodal", "model": "l7"},
                    {"name": "l7_mm_S_nodrop", "blocks": ["demo"], "act": "multimodal", "model": "l7"},
                    {"name": "l8_l7_klotho", "blocks": ["demo", "tierC_klotho"], "act": "multimodal", "model": "l7"},
                    {"name": "l6_stack_S", "blocks": [], "act": "stack", "bases": ["l2_tab__hgb"], "model": "meta_lr"}],
           "comparisons": {"primary_task": "depression", "contrasts": [{"id": "C5", "a": "l7_mm_S", "b": "l6_stack_S"}],
                           "exploratory": [{"id": "E-L8-hgb", "a_prefix": "l8_", "a_suffix": "__hgb", "b": "l2_tab__hgb"},
                                           {"id": "E-L8-l7", "a_prefix": "l8_l7_", "b": "l7_mm_S"},
                                           {"id": "E-L7-ablation", "a_prefix": "l7_mm_S_", "b": "l7_mm_S"}]}}
    avail = pd.DataFrame({"tierC_klotho": klotho, "tierC_nfl": nfl, "tierC_pfas": ids % 3 == 0}, index=pd.Index(ids, name="SEQN"))
    ds = SimpleDs(pd.DataFrame({"age": rng.integers(18, 80, n)}, index=avail.index)); ds.avail = avail
    feat = {"blocks": {"tierC_klotho": {"subsample": True}, "tierC_nfl": {"subsample": True, "weight": "WTSSNH2Y"},
                       "tierC_pfas": {"subsample": True, "weight": "WTSB2YR__PFAS_H"}, "tierC_folate_b12": {}}}
    strata = np.repeat(np.arange(1, 9), n // 8)
    design = pd.DataFrame({"SDMVSTRA": strata, "SDMVPSU": 1 + ((ids // 2) % 2), "WTMEC2YR": 1000 + ids,
                           "WTSSNH2Y": np.where(nfl, 2000.0, 0.0), "WTSB2YR__PFAS_H": 0.0}, index=avail.index)
    return cfg, ds, feat, design, y, klotho, nfl


def test_registry_pairs_expand_tier_c_addons_with_actual_references(tmp_path):
    cfg, *_ = _addon_fixture(tmp_path)
    prs = {(p["arm_a"], p["arm_b"]): p["added_blocks"] for p in report.registry_pairs(cfg, tmp_path)}
    assert prs[("l8_klotho__hgb", "l2_tab__hgb")] == ["tierC_klotho"]
    assert prs[("l8_l7_klotho", "l7_mm_S")] == ["tierC_klotho"]
    assert prs[("l8_pfas__hgb", "l2_tab__hgb")] == ["tierC_pfas"]            # configured but unrun: still listed
    assert prs[("l7_mm_S_nodrop", "l7_mm_S")] == []                           # ablation: not an add-on
    assert ("l8_l7_klotho", "l2_tab__hgb") not in prs                         # L7 add-on is never compared to HGB here
    assert prs[("l7_mm_S", "l6_stack_S")] == []                               # model comparison (C5), not an add-on


def test_addon_increments_use_observed_population_identical_ids_and_documented_weight(tmp_path):
    cfg, ds, feat, design, y, klotho, nfl = _addon_fixture(tmp_path)
    out = report.addon_increment_table(tmp_path, ds, cfg, n_boot=200, n_splits=2, design_full=design, feat_cfg=feat)
    key = lambda a, pop: out[(out.arm_a == a) & (out.population == pop)].iloc[0]
    for a, b in (("l8_klotho__hgb", "l2_tab__hgb"), ("l8_l7_klotho", "l7_mm_S")):
        r = key(a, "tierC_klotho=observed")
        ids_obs = ds.avail.index[klotho].to_numpy()
        assert r.arm_b == b and r.status == "ok" and r.n == klotho.sum() and r.ids_digest == pv.ids_digest(ids_obs)
        da, db = report.load_preds(tmp_path, "depression", a), report.load_preds(tmp_path, "depression", b)
        ref = metrics.compare_cv(da[da.seqn.isin(ids_obs)], db[db.seqn.isin(ids_obs)], n_boot=200, seed=0)
        assert r.d_auroc == pytest.approx(ref["d_auroc"]) and r.d_auroc > 0.05 and r.d_lo == pytest.approx(ref["d_auroc_lo"])
        assert pd.isna(r.weight) and "no documented component weight" in r.weight_status   # klotho: none invented
        assert key(a, "all_added=absent").d_auroc == pytest.approx(0, abs=1e-12)          # no information where absent
    nf = key("l8_nfl__hgb", "tierC_nfl=observed")
    assert nf.n == nfl.sum() and nf.status.startswith("descriptive only") and pd.isna(nf.get("d_lo"))
    assert nf.weight == "WTSSNH2Y" and nf.weighted_status.startswith("not estimated")      # sparse: weighted not estimated
    miss = out[out.arm_a == "l8_pfas__hgb"].iloc[0]
    assert miss.status.startswith("missing predictions")
    assert not (out.arm_a == "l7_mm_S_nodrop").any()


def test_addon_weight_selection_rules():
    fb = {"tierC_klotho": {"subsample": True}, "tierC_nfl": {"subsample": True, "weight": "WTSSNH2Y"},
          "tierC_pfas": {"subsample": True, "weight": "WTSB2YR__PFAS_H"}, "tierC_folate_b12": {}, "tierC_diet": {"weight": "WTDRD1"}}
    cols = ["WTMEC2YR", "WTSSNH2Y", "WTSB2YR__PFAS_H", "WTDRD1"]
    assert report.addon_weight(["tierC_nfl"], fb, cols)[0] == "WTSSNH2Y"
    assert report.addon_weight(["tierC_folate_b12"], fb, cols)[0] == "WTMEC2YR"
    assert report.addon_weight(["tierC_diet", "tierC_folate_b12"], fb, cols)[0] == "WTDRD1"
    assert report.addon_weight(["tierC_klotho"], fb, cols)[0] is None
    assert report.addon_weight(["tierC_nfl", "tierC_pfas"], fb, cols)[0] is None             # different subsamples
    assert report.addon_weight(["tierC_nfl"], fb, ["WTMEC2YR"])[0] is None                   # not in design frame


def test_addon_weighted_increment_uses_component_weight(tmp_path):
    cfg, ds, feat, design, y, klotho, nfl = _addon_fixture(tmp_path)
    feat["blocks"]["tierC_klotho"] = {"subsample": True, "weight": "WTX"}                   # pretend documented
    design["WTX"] = np.where(klotho, 3000.0, 0.0)
    out = report.addon_increment_table(tmp_path, ds, cfg, n_boot=100, n_splits=2, design_full=design, feat_cfg=feat)
    r = out[(out.arm_a == "l8_klotho__hgb") & (out.population == "tierC_klotho=observed")].iloc[0]
    assert r.weight == "WTX" and r.weighted_status == "ok" and r.n_weighted == klotho.sum()
    assert r.d_lo_w <= r.d_auroc_w <= r.d_hi_w


# ====================================================================== follow-up review: qualifications A / B
def test_dataset_rebuild_archives_previous_build_and_never_overwrites_history(tmp_path):
    from pat_mm.data import dataset as D
    c = tmp_path / "dataset"; c.mkdir()
    pv.atomic_write_json(c / "manifest.json", {"key": "old1"}); (c / "tab.parquet").write_bytes(b"v1")
    dest = D._archive_previous_build(c, "new2")
    assert dest == tmp_path / "dataset_history" / "old1" and (dest / "tab.parquet").read_bytes() == b"v1"
    (c / "tab.parquet").write_bytes(b"v1-mutated")
    assert D._archive_previous_build(c, "new2") == dest and (dest / "tab.parquet").read_bytes() == b"v1"
    assert D._archive_previous_build(c, "old1") is None                  # same key: nothing to archive


def test_matched_l7_baseline_uses_l7_split_and_validation_only_calibration(monkeypatch):
    from pat_mm.models import multimodal as mm, tabular as T
    ds = make_synthetic_dataset(n=200); cfg = load_config("smoke.yaml")
    cfg["block_sets"] = {"l2_blocks": ["demo", "ses", "labs"]}
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    tr, te = np.arange(150), np.arange(150, 200)
    seen = {"fit": [], "cal": []}
    of, oc = T.fit_predict_tabular, T.fit_sigmoid_calibrator
    def spy_fit(model, X_tr, y_tr, X_te, *a, **k):
        seen["fit"].append((len(X_tr), len(X_te))); return of(model, X_tr, y_tr, X_te, *a, **k)
    def spy_cal(p, y):
        seen["cal"].append(len(p)); return oc(p, y)
    monkeypatch.setattr(arms, "fit_predict_tabular", spy_fit)
    monkeypatch.setattr(T, "fit_sigmoid_calibrator", spy_cal)
    arm = arms.ArmSpec("l2_tab_l7size__hgb", ["demo", "ses", "labs"], "hgb", options={"matched_l7_protocol": True})
    p, info = arms.fit_predict(arm, tv, arms.Context(ds, cfg), tr, te, 7)
    itr, iva = mm.l7_inner_split(tv.y[tr], 7, cfg["multimodal"]["val_fraction"])
    assert info["inner_split"]["fit_ids_digest"] == pv.ids_digest(tv.seqn[tr[itr]])
    assert info["inner_split"]["val_ids_digest"] == pv.ids_digest(tv.seqn[tr[iva]])
    assert info["n_fit"] == len(itr) and info["n_val"] == len(iva) and info["n_outer_train"] == 150
    assert seen["fit"] == [(len(itr), len(iva) + len(te))]                # model sees fit rows only; predicts val+test
    assert seen["cal"][-1] == len(iva)                                   # final calibrator: validation rows only
    assert p.shape == (50,) and np.allclose(p, T.apply_calibrator(info["p_raw"], info["calibrator"]))


@pytest.mark.skipif(not HAS_S, reason="PAT-S weights absent")
def test_matched_l7_baseline_split_identical_to_actual_l7_fit(tmp_path):
    ds = make_synthetic_dataset(n=120); ds.act_x = ds.act_x[:, :36].copy(); ds.act_wear = ds.act_wear[:, :36].copy()
    cfg = load_config("smoke.yaml"); cfg["pat"]["input_size"] = 36
    cfg["multimodal"].update(max_epochs=1, min_epochs=1, test_time_removal=[])
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    ctx = arms.Context(ds, cfg, tmp_path / "emb")
    l7 = arms.ArmSpec("l7", ["demo", "ses", "labs"], "l7", act="multimodal")
    base = arms.ArmSpec("l2m", ["demo", "ses", "labs"], "hgb", options={"matched_l7_protocol": True})
    _, i7 = arms.fit_predict(l7, tv, ctx, np.arange(90), np.arange(90, 120), 3)
    _, ib = arms.fit_predict(base, tv, ctx, np.arange(90), np.arange(90, 120), 3)
    assert i7["inner_split"] == ib["inner_split"] and i7["n_fit"] == ib["n_fit"] < i7["n_outer_train"] == 90
    assert i7["inner_scope"]["fit_ids_digest"] == ib["inner_scope"]["fit_ids_digest"]


def test_training_size_table_reads_actual_sizes(tmp_path):
    d = tmp_path / "logs" / "fits" / "t" / "l7_mm_S"; d.mkdir(parents=True)
    pv.atomic_write_json(d / "r0_f0.json", {"protocol": "x", "n_fit": 80, "n_val": 20, "val_events": 3, "scope": {"n_fit": 100}})
    pv.atomic_write_json(d / "r0_f1.json", {"selected_C": 1.0})                     # tabular log: not listed
    t = report.training_size_table(tmp_path)
    assert len(t) == 1 and t.n_outer_train.iloc[0] == 100 and t.fit_share_of_outer_train.iloc[0] == 0.8


def test_strict_sleep_feature_set_reaches_the_model_matrix_or_fails_loudly():
    ds = make_synthetic_dataset(n=60)
    tv = TaskView(ds, "benzo", {"label": "benzo_use"})
    with pytest.raises(ValueError, match="rebuild"):                    # absent columns are never silently replaced
        tv.act_feature_columns("strict_sleep_bridge")
    ds.act_feats = act.handcrafted_features(np.nan_to_num(ds.act_x[:, :10080], nan=0.0).astype("float32")
                                            if ds.act_x.shape[1] >= 10080 else np.ones((60, 10080), "float32"),
                                            np.ones((60, 10080), "uint8"), ds.tab.index.to_numpy())
    cols = tv.act_feature_columns("strict_sleep_bridge")
    assert cols == act.ACT_FEATURE_SETS["strict_sleep_bridge"]
    arm = arms.ArmSpec("l3s", [], "lr", act="hand", options={"act_feature_set": "strict_sleep_bridge"})
    X, _ = arms.build_matrix(arm, tv, arms.Context(ds, load_config("smoke.yaml")))
    assert X.shape[1] == len(cols)
