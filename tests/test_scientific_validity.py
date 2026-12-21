"""Independent scientific audit contracts (SV01-SV27); no downloads.

Run: .venv/bin/python -m pytest tests/test_scientific_validity.py -ra
History: at the audit baseline 30 contracts were strict xfails (demonstrated defects). Each marker was removed only
after its contract passed (2026-11-12 remediation; see docs/RESOLUTION_LEDGER.md). Where an API changed, the test was
adapted to the explicit v2 interface with its substantive assertion preserved (v1 copy:
outputs/scientific_audit/baseline_pre_implementation/test_scientific_validity_v1.py). Real artifacts are optional on a
fresh checkout; the full-data acceptance run must have no skips.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pat_mm import arms, metrics, report, runner
from pat_mm.config import load_config, load_features
from pat_mm.data import actigraphy as act, features, labels
from pat_mm.data.dataset import Dataset, TaskView
from pat_mm.data.nhanes_io import read_xpt
from pat_mm.paths import DATA_PROC, NHANES_RAW, OUTPUTS, ROOT, WEIGHTS


@lru_cache(maxsize=None)
def raw(name):
    if not (NHANES_RAW / f"{name}.xpt").exists():
        pytest.skip(f"raw artifact absent: {name}")
    return read_xpt(name)


@pytest.fixture(scope="module")
def cached_tables():
    paths = [DATA_PROC / "dataset" / f"{n}.parquet" for n in ("tab", "labels", "act_feats")]
    if not all(p.exists() for p in paths):
        pytest.skip("processed NHANES tables absent")
    return tuple(pd.read_parquet(p) for p in paths)


@pytest.fixture(scope="module")
def week():
    p = DATA_PROC / "mims_2013.npz"
    if not p.exists():
        pytest.skip("minute-level cache absent")
    with np.load(p) as z:
        return {k: z[k] for k in ("seqn", "x", "wear")}


def tiny_dataset(n=12, length=36):
    rng = np.random.default_rng(81)
    idx = pd.Index(np.arange(100, 100 + n), name="SEQN")
    tab = pd.DataFrame({"age": np.full(n, 40.), "phq9_total": np.arange(n, dtype=float)}, index=idx)
    yy = np.tile([0., 1.], n // 2)
    lab = pd.DataFrame({k: yy for k in ("depression", "ssri_use", "benzo_use", "sleep_disorder", "sleep_abnormal")}, index=idx)
    blocks = {"demo": ["age"], "phq9": ["phq9_total"]}
    return Dataset(tab, lab, rng.uniform(0, 20, (n, length)).astype("float32"),
                   np.ones((n, length), "uint8"), pd.DataFrame({"mean": rng.normal(size=n)}, index=idx),
                   blocks, {c: "numeric" for c in tab}, {}, features.block_availability(tab, blocks))


def write_predictions(run, arm, p, y, repeat=0, fold=0, seqn=None):
    path = run / "preds" / "task" / arm / f"r{repeat}_f{fold}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"seqn": np.arange(len(y)) if seqn is None else seqn, "y": y, "p": p}).to_parquet(path)


def circular_summary(minutes):
    """Independent direction mean and circular SD in minutes (not linear SD)."""
    a = np.asarray(minutes, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan, np.nan
    z = np.exp(2j * np.pi * a / 1440).mean()
    r = abs(z)
    if r < 1e-10:
        return np.nan, np.nan
    return float(np.angle(z) % (2 * np.pi) * 1440 / (2 * np.pi)), float(np.sqrt(-2 * np.log(min(r, 1))) * 1440 / (2 * np.pi))


def noon_sleep_reference(wear):
    """Six observed noon-to-noon windows, all predicted sleep; no week wrap."""
    mids = []
    for start in range(720, 6 * 1440, 1440):
        ix = np.flatnonzero(wear[start:start + 1440] == 2)
        mids.append(circular_summary((ix + 720) % 1440)[0])
    return circular_summary(mids)


def test_explicit_train_scaler_is_perturbation_invariant():
    x = tiny_dataset().act_x
    tr = np.arange(8)
    z, sc = act.pat_scaled_input(x, fit_idx=tr)
    changed = x.copy(); changed[-1] += 10000
    zz, ss = act.pat_scaled_input(changed, fit_idx=tr)
    assert_allclose(sc.mean_, ss.mean_, rtol=0, atol=0)
    assert_allclose(z[:-1], zz[:-1], rtol=0, atol=0)


def test_context_training_and_untouched_test_scaling_invariant():
    # API v2: explicit fit scope (training ids) instead of the removed global `Context.scaled`.
    ds = tiny_dataset(); changed = deepcopy(ds)
    changed.act_x[-1] += 10000
    scope = arms.FitScope("depression", 0, 0, "outer_fit", tuple(int(s) for s in ds.seqn[:8]))
    a = arms.Context(ds, load_config()).scaled_for(scope, np.arange(12))
    b = arms.Context(changed, load_config()).scaled_for(scope, np.arange(12))
    assert_allclose(a[:-1], b[:-1], rtol=0, atol=1e-7)


def test_actual_frozen_encoder_embeddings_ignore_other_test_rows():
    if not (WEIGHTS / "PAT-S_21k_weights.h5").exists():
        pytest.skip("PAT-S Set B weights absent")
    pytest.importorskip("tensorflow")
    ds = tiny_dataset(); changed = deepcopy(ds); changed.act_x[-1] += 10000
    cfg = load_config(); cfg["pat"].update(input_size=36, embed_batch_size=4)
    scope = arms.FitScope("depression", 0, 0, "outer_fit", tuple(int(s) for s in ds.seqn[:8]))
    a = arms.Context(ds, cfg).embedding_for("S", scope, np.arange(12))
    b = arms.Context(changed, cfg).embedding_for("S", scope, np.arange(12))
    assert_allclose(a[:-1], b[:-1], rtol=1e-5, atol=1e-5)


def test_probe_predictions_ignore_mutated_test_sample(monkeypatch):
    # A deterministic nonlinear encoder surrogate isolates the orchestration defect.
    # The preceding test separately verifies the actual pretrained encoder.
    from pat_mm.models import pat_keras
    monkeypatch.setattr(pat_keras, "embed", lambda x, *a: np.tanh(x[:, :3]))
    monkeypatch.setattr(arms, "fit_predict_tabular", lambda model, x, y, te, *a, **kw:   # v2 passes keyword options
                        LogisticRegression(C=1).fit(x, y).predict_proba(te)[:, 1])
    ds = tiny_dataset(); changed = deepcopy(ds); changed.act_x[-1] += 10000
    cfg = load_config(); spec = arms.ArmSpec("probe", [], "lr", "pat_probe", "S")
    tr, te = np.arange(8), np.arange(8, 12)
    tv = TaskView(ds, "depression", cfg["tasks"]["depression"])
    vv = TaskView(changed, "depression", cfg["tasks"]["depression"])
    p, _ = arms.fit_predict(spec, tv, arms.Context(ds, cfg), tr, te, 0)
    q, _ = arms.fit_predict(spec, vv, arms.Context(changed, cfg), tr, te, 0)
    assert_allclose(p[:-1], q[:-1], rtol=0, atol=1e-7)


def test_embedding_cache_invalidates_on_changed_inputs(tmp_path, monkeypatch):
    from pat_mm.models import pat_keras
    monkeypatch.setattr(pat_keras, "embed", lambda x, *a: np.tanh(x[:, :3]))
    ds = tiny_dataset(); changed = deepcopy(ds); changed.act_x[0] += 10
    cfg = load_config()
    scope = arms.FitScope("depression", 0, 0, "outer_fit", tuple(int(s) for s in ds.seqn[:8]))
    arms.Context(ds, cfg, tmp_path).embedding_for("S", scope, np.arange(12))
    cached = arms.Context(changed, cfg, tmp_path).embedding_for("S", scope, np.arange(12))
    fresh = arms.Context(changed, cfg).embedding_for("S", scope, np.arange(12))
    assert_allclose(cached, fresh)


def test_minute_scaling_cannot_be_absorbed_by_shared_patch_projection():
    # Patch size 1 is a special case of Dense shared across patches. Distinct
    # minute scales require incompatible shared weights even before attention.
    w = 3.; scale = np.array([2., 5.])
    implied_weights = w / scale
    assert implied_weights[0] != implied_weights[1]
    # Scalar positive affine score transforms DO preserve AUROC.
    y = [0, 1, 0, 1]; s = np.array([.1, .4, .3, .9])
    assert metrics.auroc(y, s) == metrics.auroc(y, 2 * s + 9)


def test_encoder_numerically_matches_authors_notebook():
    import ast
    import json
    tf = pytest.importorskip("tensorflow")
    from pat_mm.models import pat_keras as pk
    if not (WEIGHTS / "PAT-S_21k_weights.h5").exists():
        pytest.skip("PAT-S Set B weights absent")
    books = list(ROOT.glob("*Fine_tune_PAT*.ipynb"))
    if not books:
        pytest.skip("authors' reference notebook absent")
    cells = json.loads(books[0].read_text())["cells"]
    source = next("".join(c["source"]) for c in cells if "def load_encoder_model(" in "".join(c["source"]))
    wanted = {"TransformerBlock", "get_positional_embeddings", "load_encoder_model"}
    definitions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    namespace = {"tf": tf, "layers": tf.keras.layers, "models": tf.keras.models,
                 "Input": tf.keras.Input, "encoder_num_heads": 6, "encoder_ff_dim": 256, "encoder_rate": .1}
    # Execute only these three inspected definitions, never the notebook's installs/downloads.
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "<author reference definitions>", "exec"), namespace)
    ref = namespace["load_encoder_model"](360, 18, 96, 1, str(WEIGHTS / "PAT-S_21k_weights.h5"))
    actual = pk.load_encoder("S", input_size=360, return_attention=True)
    x = np.random.default_rng(31).normal(size=(2, 360)).astype("float32")
    for a, b in zip(ref(x, training=False), actual(x, training=False), strict=True):
        assert_allclose(np.asarray(a), np.asarray(b), atol=2e-5, rtol=2e-5)


def test_tutorial_masked_loss_indexing_does_not_select_whole_patches():
    import ast
    import json
    tf = pytest.importorskip("tensorflow")
    books = list(ROOT.glob("*Self_Supervised*.ipynb"))
    if not books:
        pytest.skip("authors' pretraining notebook absent")
    source = next("".join(c["source"]) for c in json.loads(books[0].read_text())["cells"]
                  if "class MaskedMSELayer(" in "".join(c["source"]))
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "MaskedMSELayer")
    ns = {"tf": tf, "layers": tf.keras.layers}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<author masked loss>", "exec"), ns)
    truth = np.zeros((2, 12), "float32"); prediction = truth.copy(); prediction[1, 6:9] = 1
    actual = ns["MaskedMSELayer"]()(tf.constant(truth), tf.constant(prediction), tf.constant([2]), mse_only_masked=True)
    correct = np.mean((truth.reshape(2, 4, 3)[:, [2]] - prediction.reshape(2, 4, 3)[:, [2]]) ** 2)
    # Observational test of the supplied tutorial, not a requirement to edit it.
    assert float(actual) == 0 and correct == .5


def test_ensemble_other_test_sample_independence(tmp_path):
    y = [0, 0, 1, 0, 1, 0]
    cfg = {"ensembles": [{"name": "ens", "members": ["a", "b"]}]}
    write_predictions(tmp_path, "a", [.05, .1, .4, .2, .7, .15], y)
    write_predictions(tmp_path, "b", [.12, .2, .5, .3, .6, .1], y)
    report.make_ensembles(tmp_path, cfg)
    before = report.load_preds(tmp_path, "task", "ens").p.to_numpy()
    write_predictions(tmp_path, "a", [.05, .1, .4, .2, .7, .99999], y)
    report.make_ensembles(tmp_path, cfg)
    after = report.load_preds(tmp_path, "task", "ens").p.to_numpy()
    assert_allclose(before[:-1], after[:-1], atol=1e-7, rtol=0)


def test_ensemble_preserves_calibrated_constant_risk(tmp_path):
    y = np.r_[1, np.zeros(9)]
    for member in ("a", "b"):
        write_predictions(tmp_path, member, np.full(10, .1), y)
    report.make_ensembles(tmp_path, {"ensembles": [{"name": "ens", "members": ["a", "b"]}]})
    assert_allclose(report.load_preds(tmp_path, "task", "ens").p, .1, atol=1e-6)


def test_zero_mean_logits_do_not_imply_mean_probability_one_half():
    z = np.array([-1., -1., 2.])
    assert z.mean() == 0
    assert abs(expit(z).mean() - .5) > .02


def test_raw_phq_and_sleep_labels_match_independent_reconstruction(cached_tables):
    _, yy, _ = cached_tables
    d = raw("DPQ_H").set_index("SEQN")
    items = d[[f"DPQ0{i}0" for i in range(1, 10)]]
    total = items.where(items.isin(range(4))).sum(axis=1, min_count=9).reindex(yy.index)
    assert_allclose(yy.phq9_total, total, equal_nan=True)
    assert_allclose(yy.depression, (total >= 10).astype(float).where(total.notna()), equal_nan=True)
    sl = raw("SLQ_H").set_index("SEQN").reindex(yy.index)
    disorder = sl.SLQ060.map({1: 1., 2: 0.})
    hours = sl.SLD010H.where(sl.SLD010H.between(2, 12))
    extreme = ((hours <= 5) | (hours >= 12)).where(hours.notna())
    abnormal = pd.Series(np.nan, index=yy.index)
    abnormal[(disorder == 1) | (extreme == True)] = 1.
    abnormal[(disorder == 0) & (extreme == False)] = 0.
    assert_allclose(yy.sleep_disorder, disorder, equal_nan=True)
    assert_allclose(yy.sleep_abnormal, abnormal, equal_nan=True)


def test_special_codes_are_variable_specific_and_valid_values_survive(cached_tables):
    tab, yy, _ = cached_tables
    # These are genuine values: race category 7, seven/nine hours sleep,
    # 7/9 PHQ totals, and measured glucose 99. A blanket sentinel test is wrong.
    for s, values in [(tab.race3, [7]), (tab.sleep_hours, [7, 9]),
                      (yy.phq9_total, [7, 9]), (tab.glucose_fasting, [99])]:
        assert s.isin(values).any()


def test_all_configured_raw_refusal_codes_become_missing(cached_tables):
    tab, _, _ = cached_tables
    cfg = load_features()
    for block in cfg["blocks"].values():
        for v in block["vars"]:
            if "file" not in v or not v.get("na"):
                continue
            rr = raw(v["file"]).set_index("SEQN")[v["col"]].reindex(tab.index)
            bad = rr.isin(cfg["na_sets"][v["na"]])
            assert tab.loc[bad, v["name"]].isna().all(), v["name"]


def test_medication_known_drug_labels_match_raw_records(cached_tables):
    _, yy, _ = cached_tables
    rx = raw("RXQ_RX_H"); dr = raw("RXQ_DRUG").set_index("RXDDRGID")
    names = rx.RXDDRGID.map(dr.RXDDRUG).fillna("").str.upper()
    ssri = names.str.contains(r"CITALOPRAM|ESCITALOPRAM|FLUOXETINE|FLUVOXAMINE|PAROXETINE|SERTRALINE", regex=True)
    text = dr[[c for c in dr if c.startswith("RXDDCN")]].fillna("").agg(" ".join, axis=1).str.lower()
    benzo = rx.RXDDRGID.map(text.str.contains("benzodiazepine")).fillna(False)
    valid = rx.RXDUSE.isin([1, 2]).groupby(rx.SEQN).any()
    unknown_ids = rx.loc[(rx.RXDUSE == 1) & ~rx.RXDDRGID.isin(dr.index), "SEQN"]
    known = yy.index.difference(unknown_ids)
    for name, flag in [("ssri_use", ssri), ("benzo_use", benzo)]:
        expected = flag.groupby(rx.SEQN).any().astype(float).where(valid).reindex(known)
        assert_allclose(yy.loc[known, name], expected, equal_nan=True)


def test_cognitive_scores_are_in_codebook_ranges(cached_tables):
    tab, _, _ = cached_tables
    for name, upper in [("cerad_delayed_recall", 10), ("animal_fluency", 100), ("dsst", 133)]:
        assert tab[name].dropna().between(0, upper).all(), name


def test_raw_selected_columns_rebuild_cached_table(cached_tables):
    tab, _, _ = cached_tables
    # Independent transformations, without build_tabular/_apply_op.
    for block in load_features()["blocks"].values():
        for v in block["vars"]:
            if "file" not in v:
                continue
            s = raw(v["file"]).set_index("SEQN")[v["col"]].reindex(tab.index).astype(float)
            na = load_features()["na_sets"].get(v.get("na"), [])
            s = s.mask(s.isin(na))
            op = v.get("op")
            if op in ("male", "yesno"):
                s = s.map({1.: 1., 2.: 0.})
            elif op == "log":
                s = np.log(s.where(s > 0))
            elif op == "log1p":
                s = np.log1p(s.where(s >= 0))
            assert_allclose(tab[v["name"]], s, equal_nan=True, err_msg=v["name"])


def test_unidentified_medication_does_not_become_known_negative():
    drug = pd.DataFrame({"RXDDRGID": ["d1"], "RXDDRUG": ["SERTRALINE"], "RXDDCN1A": ["ANTIDEPRESSANTS"]})
    rx = pd.DataFrame({"SEQN": [1, 2, 3], "RXDUSE": [1, 2, 1], "RXDDRGID": ["", "", "d1"]})
    out = labels.medication_labels(rx, drug)
    assert np.isnan(out.loc[1, "ssri_use"])
    assert out.loc[2, "ssri_use"] == 0 and out.loc[3, "ssri_use"] == 1


def test_three_valued_sleep_or_and_phq_missingness():
    d = pd.DataFrame({"SEQN": range(5), "SLQ060": [1, 9, 2, 9, 2], "SLD010H": [99, 4, 99, 99, 7]})
    assert_allclose(labels.sleep_labels(d).sleep_abnormal, [1, 1, np.nan, np.nan, 0], equal_nan=True)
    q = pd.DataFrame({"SEQN": range(3), **{f"DPQ0{i}0": [0, 1, 3] for i in range(1, 10)}})
    q.loc[1, "DPQ030"] = 7
    assert_allclose(labels.phq9_labels(q).depression, [0, np.nan, 1], equal_nan=True)


def test_tooth_code_four_is_absent_five_is_root_fragment():
    # CDC: 4 absent, 5 root fragment present. Do not "fix" by counting 5 as absent.
    teeth = [f"OHX{n:02d}TC" for n in list(range(2, 16)) + list(range(18, 32))]
    df = pd.DataFrame({"SEQN": [1], "OHDDESTS": [1], **{c: [2] for c in teeth}})
    df.loc[0, teeth[:3]] = [4, 5, 3]
    assert features.n_teeth_missing({"OHXDEN_H": df}, {}).iloc[0] == 1


def test_unassessable_tooth_is_missing():
    teeth = [f"OHX{n:02d}TC" for n in list(range(2, 16)) + list(range(18, 32))]
    df = pd.DataFrame({"SEQN": [1], "OHDDESTS": [1], **{c: [2] for c in teeth}})
    df.loc[0, teeth[0]] = 9
    assert np.isnan(features.n_teeth_missing({"OHXDEN_H": df}, {}).iloc[0])


def test_actigraphy_complete_data_bounds_and_iv_can_exceed_two():
    hourly = np.tile([0., 3.], 84)
    x = np.repeat(hourly, 60)[None, :].astype("float32")
    f = act.handcrafted_features(x, np.ones_like(x, "uint8"), np.array([1])).iloc[0]
    assert 0 <= f.IS_obs <= 1 + 1e-6
    assert 0 <= f.RA_mims <= 1 and f.M10_mims >= f.L5_mims >= 0
    assert f.IV_obs == pytest.approx(4., abs=1e-5)  # IV is not bounded by 2.


def test_is_is_bounded_with_missing_hours():
    hh = np.zeros((7, 24)); hh[0, 0] = 9; hh[1:, 0] = np.nan
    x = np.repeat(hh.ravel(), 60)[None, :].astype("float32")
    f = act.handcrafted_features(x, np.ones_like(x, "uint8"), np.array([1]))
    assert 0 <= f.IS_obs.iloc[0] <= 1 + 1e-6


def test_real_cached_is_is_bounded(cached_tables):
    f = cached_tables[2]                      # rebuilt primary table; legacy values stay in data_proc/legacy_v1
    assert f.IS_obs.notna().sum() > 1000 and f.IS_obs.dropna().between(0, 1 + 1e-5).all()


def test_m10_l5_have_raw_mims_units():
    x = np.full((1, 10080), 9., "float32")
    f = act.handcrafted_features(x, np.ones_like(x, "uint8"), np.array([1]))
    assert_allclose(f[["M10_mims", "L5_mims"]], [[9., 9.]], atol=1e-4)
    assert f.RA_mims.iloc[0] == pytest.approx(0, abs=1e-5)


def test_circular_calendar_midpoint_handles_regular_midnight_spanning_sleep():
    mask = np.zeros(1440, bool); mask[23 * 60:] = True; mask[:7 * 60] = True
    assert act._circ_mean_minutes(mask) == pytest.approx(179.5, abs=1e-7)


def test_sleep_midpoint_uses_complete_noon_windows_and_circular_summary():
    w = np.ones(10080, "uint8")
    for d, center in enumerate([1430, 1450, 1430, 1450, 1430, 1450]):
        start = d * 1440 + center - 240
        w[start:start + 480] = 2
    expected_mean, expected_sd = noon_sleep_reference(w)
    f = act.handcrafted_features(np.ones((1, 10080), "float32"), w[None, :], np.array([1])).iloc[0]
    delta = (f.sleep_centroid_mean_min - expected_mean + 720) % 1440 - 720
    assert abs(delta) < 1e-5
    assert f.sleep_centroid_sd_min == pytest.approx(expected_sd, abs=1e-5)
    # single full-coverage bouts: the separately named main-bout midpoint must agree exactly
    assert abs((f.sleep_mainbout_mid_mean_min - expected_mean + 720) % 1440 - 720) < 1e-5
    assert f.sleep_mainbout_mid_sd_min == pytest.approx(expected_sd, abs=1e-5)


def test_sleep_minutes_require_valid_signal():
    x = np.ones((1, 10080), "float32"); w = np.ones_like(x, "uint8")
    x[:, :480] = np.nan; w[:, :480] = 2
    f = act.handcrafted_features(x, w, np.array([1]))
    assert f.sleep_min_per_day.iloc[0] == 0


def test_nonwear_is_missing_in_real_cache(week):
    assert np.isnan(week["x"][week["wear"] == 3]).all()


def test_unknown_wear_is_not_known_wear_in_real_cache(week):
    unknown = week["wear"] == 4
    assert np.isnan(week["x"][unknown]).all()


def test_repeated_prediction_averaging_changes_the_estimand(tmp_path):
    y = np.array([0, 0, 1, 1]); p0 = [.6, .1, .9, .4]; p1 = [.1, .6, .4, .9]
    for r, p in enumerate((p0, p1)):
        write_predictions(tmp_path, "a", p, y, repeat=r)
    bag = report.oof(tmp_path, "task", "a", n_splits=1)
    assert np.mean([metrics.auroc(y, p0), metrics.auroc(y, p1)]) == .75
    assert metrics.auroc(bag.y, bag.p) == 1.


def test_pooled_auc_is_not_fold_auc_and_neither_is_automatically_invalid():
    y = np.array([0, 1, 0, 1]); p = np.array([.8, .9, .1, .2])
    assert np.mean([metrics.auroc(y[:2], p[:2]), metrics.auroc(y[2:], p[2:])]) == 1.
    assert metrics.auroc(y, p) == .75


def test_duplicate_participant_predictions_are_rejected(tmp_path):
    write_predictions(tmp_path, "a", [.2, .8], [0, 1], fold=0, seqn=[10, 11])
    write_predictions(tmp_path, "a", [.3, .9], [0, 1], fold=1, seqn=[10, 11])
    rejected = False
    try:
        d = report.oof(tmp_path, "task", "a", n_splits=2)
        rejected = d.empty
    except ValueError:
        rejected = True
    assert rejected


def test_conflicting_labels_in_paired_report_are_rejected(tmp_path):
    y = np.array([0, 1] * 10)
    write_predictions(tmp_path, "ref", np.linspace(.1, .9, 20), y)
    write_predictions(tmp_path, "a", np.linspace(.2, .8, 20), 1 - y)
    rejected = False
    try:
        report.ladder_table(tmp_path, ["task"], "ref", n_splits=1, n_boot=10)
    except ValueError:
        rejected = True
    assert rejected


def test_balanced_class_weight_changes_risk_and_brier():
    y = np.r_[np.ones(100), np.zeros(900)]; x = np.zeros((1000, 1))
    plain = LogisticRegression(C=1).fit(x, y).predict_proba(x)[:, 1]
    balanced = LogisticRegression(C=1, class_weight="balanced").fit(x, y).predict_proba(x)[:, 1]
    assert_allclose(plain.mean(), .1, atol=.002); assert_allclose(balanced.mean(), .5, atol=.002)
    assert metrics.brier(y, balanced) - metrics.brier(y, plain) > .15
    corrected = expit(logit(balanced) + np.log(.1 / .9))
    assert_allclose(corrected.mean(), .1, atol=.002)


def test_inner_lr_tuning_refits_preprocessing(monkeypatch):
    from sklearn.impute import SimpleImputer
    from pat_mm.models.tabular import make_lr
    sizes = []
    original = SimpleImputer.fit
    def spy(self, x, *args, **kw):
        sizes.append(len(x))
        return original(self, x, *args, **kw)
    monkeypatch.setattr(SimpleImputer, "fit", spy)
    cfg = load_config(); ds = tiny_dataset(n=60)
    make_lr(cfg, [], 2).fit(ds.act_x[:, :2], np.tile([0, 1], 30))
    assert any(n < 60 for n in sizes), sizes


def test_finite_monte_carlo_bootstrap_p_is_positive():
    y = np.tile([0, 1], 30)
    result = metrics.paired_bootstrap_diff(y, y * .8 + .1, 1 - y * .8 - .1, n_boot=31)
    assert 0 < result["bootstrap_tail_compatibility"] <= 1 and 0 < result["p_centered_approx"] <= 1


def test_paired_bootstrap_identical_models_and_swap_symmetry():
    y = np.tile([0, 1], 30); rng = np.random.default_rng(4)
    a, b = rng.random(60), rng.random(60)
    same = metrics.paired_bootstrap_diff(y, a, a, n_boot=40)
    assert same["diff"] == same["lo"] == same["hi"] == 0 and same["bootstrap_tail_compatibility"] == 1
    ab = metrics.paired_bootstrap_diff(y, a, b, n_boot=40)
    ba = metrics.paired_bootstrap_diff(y, b, a, n_boot=40)
    assert_allclose([ab["diff"], ab["lo"], ab["hi"]], [-ba["diff"], -ba["hi"], -ba["lo"]])


def test_ladder_includes_brier_and_calibration(tmp_path):
    y = np.tile([0, 1], 10)
    write_predictions(tmp_path, "ref", np.full(20, .5), y)
    t = report.ladder_table(tmp_path, ["task"], "ref", n_splits=1, n_boot=10)
    assert {"brier", "prevalence", "mean_prediction", "calibration_intercept", "calibration_slope"} <= set(t)


def test_scheduler_enforces_every_declared_forbidden_block():
    cfg = load_config(); ds = tiny_dataset()
    tvs = {name: TaskView(ds, name, tc) for name, tc in cfg["tasks"].items()}
    jobs = runner.plan_jobs(cfg, tvs, arms.resolve_arms(cfg), log=lambda *a: None)
    for job in jobs:
        assert not (set(job.arm.blocks) & tvs[job.task].forbidden)


@pytest.mark.parametrize("task", ["sleep_disorder", "sleep_abnormal"])
def test_primary_sleep_task_forbids_phq_overlap(task):
    # Conservative primary benchmark contract; flagged secondary overlap is legitimate.
    assert "phq9" in load_config()["tasks"][task]["forbidden_blocks"]


def test_direct_fit_rejects_forbidden_block(monkeypatch):
    ds = tiny_dataset(); cfg = load_config(); tv = TaskView(ds, "depression", cfg["tasks"]["depression"])
    monkeypatch.setattr(arms, "fit_predict_tabular", lambda *a: np.full(4, .1))
    rejected = False
    try:
        arms.fit_predict(arms.ArmSpec("bad", ["phq9"], "lr"), tv, arms.Context(ds, cfg), np.arange(8), np.arange(8, 12), 0)
    except ValueError:
        rejected = True
    assert rejected


def test_sleep_tasks_have_a_function_only_overlap_arm():
    cfg = load_config(); resolved = arms.resolve_arms(cfg)
    for task in ("sleep_disorder", "sleep_abnormal"):
        forbidden = set(cfg["tasks"][task]["forbidden_blocks"])
        assert any("overlap_function" in a.blocks and not (set(a.blocks) & forbidden) for a in resolved)


def test_frozen_probe_plus_l2_is_configured():
    cfg = load_config(); required = set(cfg["block_sets"]["l2_blocks"])
    assert any(a.act == "pat_probe" and required <= set(a.blocks) for a in arms.resolve_arms(cfg))


def test_nested_oof_stacking_is_configured():
    assert load_config().get("stacking")


def test_multimodal_encoder_component_exists():
    assert (ROOT / "pat_mm/models/multimodal.py").exists()


def test_real_tables_have_unique_aligned_ids_and_binary_targets(cached_tables, week):
    tab, yy, ff = cached_tables
    assert tab.index.is_unique and yy.index.equals(tab.index) and ff.index.equals(tab.index)
    assert np.isin(tab.index, week["seqn"]).all()
    for col in ("depression", "ssri_use", "benzo_use", "sleep_disorder", "sleep_abnormal"):
        assert yy[col].dropna().isin([0, 1]).all()


def test_real_structural_age_gates_and_joint_complete_case_cliff(cached_tables):
    tab, _, _ = cached_tables
    assert tab.loc[tab.age < 40, ["smell_problem", "taste_problem"]].isna().all().all()
    assert tab.loc[tab.age < 60, ["cerad_delayed_recall", "animal_fluency", "dsst"]].isna().all().all()
    assert tab.loc[tab.age >= 60, ["dxa_total_fat_pct", "dxa_trunk_fat_pct"]].isna().all().all()
    assert tab.notna().all(axis=1).sum() == 0


def test_dataset_preserves_survey_design_metadata():
    assert {"survey", "availability_reasons"} <= set(Dataset.__dataclass_fields__)


def test_weighted_auc_formula_is_pairwise_and_scale_invariant():
    y = np.array([0, 1, 0, 1]); p = np.array([.2, .8, .9, .8]); w = np.array([1., 2., 5., 3.])
    pos, neg = np.flatnonzero(y), np.flatnonzero(1 - y)
    pair = np.array([[float(p[i] > p[j]) + .5 * float(p[i] == p[j]) for j in neg] for i in pos])
    expected = (pair * w[pos, None] * w[None, neg]).sum() / (w[pos].sum() * w[neg].sum())
    assert roc_auc_score(y, p, sample_weight=w) == pytest.approx(expected)
    assert roc_auc_score(y, p, sample_weight=100 * w) == pytest.approx(expected)


def test_smoke_cannot_diagnose_finetuning_collapse():
    p = OUTPUTS / "smoke" / "logs" / "jobs.jsonl"
    if not p.exists():
        pytest.skip("original smoke jobs absent")
    jobs = pd.read_json(p, lines=True); ft = jobs[jobs.arm.str.startswith("l5_")]
    assert len(ft) and (ft.epochs_run == 1).all() and (ft.n_train < 400).all()


def test_resume_rejects_changed_scientific_config(tmp_path, monkeypatch):
    cfg = load_config("smoke.yaml"); cfg["run"]["subsample"] = None
    cfg["tasks"] = {"depression": cfg["tasks"]["depression"]}
    cfg["arms"] = [{"name": "demo", "blocks": ["demo"], "model": "lr"}]
    ds = tiny_dataset()
    monkeypatch.setattr(runner, "env_info", lambda: {})
    runner.run_experiment(cfg, "audit", ds=ds, out_root=tmp_path, dry_run=True)
    changed = deepcopy(cfg); changed["tabular"]["lr"]["Cs"] = [999.]
    rejected = False
    try:
        runner.run_experiment(changed, "audit", ds=ds, out_root=tmp_path, dry_run=True)
    except ValueError:
        rejected = True
    assert rejected


def test_rebuild_command_persists_refreshed_dataset(tmp_path, monkeypatch):
    import runpy
    import sys
    from pat_mm.data import dataset as mod
    ds = tiny_dataset(length=10080); cfg = load_config()
    ds.tab.attrs.update(kinds=ds.kinds, tiers=ds.tiers)
    monkeypatch.setattr(mod, "DATA_PROC", tmp_path)
    monkeypatch.setattr(mod, "load_features", lambda: {"blocks": {}})
    monkeypatch.setattr(mod, "required_nhanes_files", lambda *a: [])
    monkeypatch.setattr(mod, "load_files", lambda *a: {"DEMO_H": pd.DataFrame({"SEQN": ds.seqn})})
    monkeypatch.setattr(mod, "build_tabular", lambda *a, **kw: (ds.tab, ds.blocks))
    monkeypatch.setattr(mod, "build_labels", lambda *a, **kw: ds.labels)
    # API v2: minute arrays carry QC flags (0 = clean); the fake raw data have no flagged minutes.
    monkeypatch.setattr(mod.act, "build_week_arrays", lambda: {"seqn": ds.seqn, "x": ds.act_x, "wear": ds.act_wear,
                                                               "qc": np.zeros_like(ds.act_wear)})
    monkeypatch.setattr(mod.act, "handcrafted_features", lambda *a: ds.act_feats)
    monkeypatch.setattr(sys, "argv", ["01_build_dataset.py", "--rebuild"])
    runpy.run_path(str(ROOT / "scripts/01_build_dataset.py"), run_name="__main__")
    assert (tmp_path / "dataset/tab.parquet").exists()


def test_resource_sampling_survives_denied_swap_query(monkeypatch):
    import time
    from pat_mm.utils import resources
    def denied():
        raise OSError("sandbox denied swap statistics")
    monkeypatch.setattr(resources.psutil, "swap_memory", denied)
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(percent=50, available=8e9))
    monkeypatch.setattr(resources.psutil, "cpu_percent", lambda **kw: 0.)
    mon = resources.ResourceMonitor()
    mon._last_thermal = (time.time(), 100., True)
    monkeypatch.setattr(mon, "_tree_rss_mb", lambda: (100., 100.))
    sampled = None
    try:
        sampled = mon._sample()
    except OSError:
        pass
    assert sampled is not None and pd.isna(sampled["swap_used_gb"])
