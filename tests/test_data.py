import numpy as np
import pandas as pd
from pat_mm.data.nhanes_io import snap_zeros
from pat_mm.data import labels as L
from pat_mm.data import features as F
from pat_mm.data import actigraphy as act


def test_snap_zeros_fixes_sas_zero():
    df = pd.DataFrame({"a": [5.397605346934028e-79, 1.0, np.nan, 3.0]})
    out = snap_zeros(df)["a"].tolist()
    assert out[0] == 0.0 and out[1] == 1.0 and np.isnan(out[2]) and out[3] == 3.0


def test_phq9_labels_complete_cases_and_threshold():
    items = {f"DPQ0{i}0": [1, 1, 0, 3] for i in range(1, 10)}   # row0: 9 -> neg, row1: 9 -> neg, row2: 0, row3: 27
    d = pd.DataFrame({"SEQN": [1, 2, 3, 4], **items})
    d.loc[1, "DPQ010"] = 9      # "don't know" -> incomplete -> NaN
    d.loc[0, ["DPQ010", "DPQ020"]] = [3, 3]  # total 9+4 = 13 -> positive
    out = L.phq9_labels(d)
    assert out.loc[1, "depression"] == 1 and out.loc[1, "phq9_total"] == 13
    assert np.isnan(out.loc[2, "phq9_total"]) and np.isnan(out.loc[2, "depression"])
    assert out.loc[3, "depression"] == 0 and out.loc[4, "depression"] == 1


def test_medication_labels_ssri_benzo_and_validity():
    drug = pd.DataFrame({"RXDDRGID": ["d1", "d2", "d3"], "RXDDRUG": ["SERTRALINE", "LORAZEPAM", "METFORMIN"],
                         "RXDDCN1A": ["CNS", "CNS", "METAB"], "RXDDCN1B": ["ANTIDEPRESSANTS", "ANXIOLYTICS, SEDATIVES, AND HYPNOTICS", "x"],
                         "RXDDCN1C": ["y", "BENZODIAZEPINES", "z"]})
    rx = pd.DataFrame({"SEQN": [1, 1, 2, 3, 4], "RXDUSE": [1, 1, 1, 2, 9],
                       "RXDDRGID": ["d1", "d2", "d3", None, None]})
    out = L.medication_labels(rx, drug)
    assert out.loc[1, "ssri_use"] == 1 and out.loc[1, "benzo_use"] == 1 and out.loc[1, "antidep_use"] == 1
    assert out.loc[2, "ssri_use"] == 0 and out.loc[3, "benzo_use"] == 0
    assert np.isnan(out.loc[4, "ssri_use"])     # no valid medication interview


def test_sleep_labels_paper_definition():
    d = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "SLQ060": [2, 1, 2, 2, 2], "SLD010H": [8, 8, 12, 5, 99]})
    out = L.sleep_labels(d)
    assert out.sleep_abnormal.tolist()[:4] == [0.0, 1.0, 1.0, 1.0] and np.isnan(out.sleep_abnormal.iloc[4])
    assert out.sleep_disorder.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]


def test_build_tabular_ops_and_derived():
    files = {"DEMO_H": pd.DataFrame({"SEQN": [1, 2, 3], "RIAGENDR": [1.0, 2.0, 2.0]}),
             "ALQ_H": pd.DataFrame({"SEQN": [1, 2, 3], "ALQ101": [1.0, 2.0, 9.0]}),
             "BPX_H": pd.DataFrame({"SEQN": [1, 2, 3], "BPXSY1": [120.0, 0.0, 130.0], "BPXSY2": [110.0, np.nan, 140.0],
                                    "BPXSY3": [np.nan] * 3, "BPXSY4": [np.nan] * 3, "BPXDI1": [70.0, 0.0, 20.0],
                                    "BPXDI2": [80.0, np.nan, np.nan], "BPXDI3": [np.nan] * 3, "BPXDI4": [np.nan] * 3})}
    cfg = {"na_sets": {"c79": [7, 9]}, "blocks": {"b": {"tier": "A", "vars": [
        {"name": "male", "file": "DEMO_H", "col": "RIAGENDR", "op": "male"},
        {"name": "alc", "file": "ALQ_H", "col": "ALQ101", "na": "c79", "op": "yesno"},
        {"name": "sbp", "fn": "bp_sys_mean"}, {"name": "dbp", "fn": "bp_dia_mean"},
        {"name": "dbp30", "fn": "bp_dia_mean", "args": {"min_valid": 30}}]}}}
    t, blocks = F.build_tabular(files, cfg)
    assert t.male.tolist() == [1, 0, 0] and t.alc.tolist()[:2] == [1, 0] and np.isnan(t.alc.iloc[2])
    assert t.sbp.tolist()[0] == 115 and np.isnan(t.sbp.iloc[1]) and t.sbp.iloc[2] == 135   # 0 readings ignored
    # primary protocol (v2): only 0 (sounds to zero) is not a measurement; a low non-zero reading is kept
    assert t.dbp.tolist()[0] == 75 and np.isnan(t.dbp.iloc[1]) and t.dbp.iloc[2] == 20
    # named sensitivity: the legacy <30 reliability cutoff
    assert t.dbp30.tolist()[0] == 75 and np.isnan(t.dbp30.iloc[1]) and np.isnan(t.dbp30.iloc[2])
    assert blocks == {"b": ["male", "alc", "sbp", "dbp", "dbp30"]}


def test_actigraphy_validity_and_features_shapes():
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(5, 3, (5, 10080))).astype("float32")
    x[0, : 5 * 1440] = np.nan                  # only 2 valid days -> invalid
    wear = np.ones_like(x, dtype="uint8")
    wear.reshape(5, 7, 1440)[:, :, :420] = 2   # first 7 h of each day = predicted sleep
    assert act.wear_valid_mask(x).tolist() == [False, True, True, True, True]
    f = act.handcrafted_features(x, wear, np.arange(5))
    assert f.shape[0] == 5 and {"IS_obs", "IV_obs", "RA_mims", "M10_mims", "L5_mims", "evening_share_mims"} <= set(f.columns)
    assert set(act.ACT_PREDICTORS) <= set(f.columns)
    assert np.isfinite(f.drop(index=0)[act.ACT_PREDICTORS].to_numpy()).all()
    z, sc = act.pat_scaled_input(x)
    assert z.shape == x.shape and abs(z.mean()) < 1e-3 and not np.isnan(z).any()
