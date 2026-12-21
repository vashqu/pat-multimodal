"""Gate-1 validation of the REBUILT v2 dataset against the archived legacy v1 caches (read-only on both).

Writes outputs/scientific_audit/rebuild_v2_validation.json (never the historical evidence.json):
task counts old/new, label changes, availability (any/all/reasons), actigraphy QC/coverage, IS/IV bounds, old vs new
sleep-timing sensitivity, alignment reconciliation, eligibility and sentinel audits, persistence round trip.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pat_mm import provenance as pv
from pat_mm.config import load_config, load_features
from pat_mm.data import actigraphy as act
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.data.nhanes_io import read_xpt
from pat_mm.paths import DATA_PROC, OUTPUTS

warnings.simplefilter("ignore", RuntimeWarning)


def q(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return {"n": int(len(a))} | ({k: float(v) for k, v in zip(["min", "median", "p95", "max"], np.quantile(a, [0, .5, .95, 1]))} if len(a) else {})


def dist(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 720) % 1440 - 720)


def main():
    cfg = load_config()
    ds = build_dataset(cfg, log=lambda *a: None)
    again = build_dataset(cfg, log=lambda *a: None)
    old_dir = DATA_PROC / "legacy_v1" / "dataset"
    otab, olab, ofeat = (pd.read_parquet(old_dir / f"{n}.parquet") for n in ("tab", "labels", "act_feats"))
    ev = {"dataset_manifest": pv.read_json(DATA_PROC / "dataset" / "manifest.json")}
    ev["persistence_round_trip_identical"] = again.content_digest() == ds.content_digest()
    ev["rows"] = {"v2_dataset_rows_any_rule": len(ds), "legacy_rows": len(otab)}
    ev["cohort_rule_pass_counts"] = {c: int(ds.cohort[c].sum()) for c in ds.cohort if c.startswith("pass_")}
    rows = []
    for name, t in cfg["tasks"].items():
        tv = TaskView(ds, name, t)
        oy = olab[t["label"]]; ok = oy.notna() & (otab.age >= t.get("min_age", 18))
        rows.append({"task": name, "v2_n": len(tv), "v2_events": int(tv.y.sum()), "v2_prevalence": round(tv.prevalence, 5),
                     "legacy_n": int(ok.sum()), "legacy_events": int(oy[ok].sum())})
        for rule in act.RULES:
            tr = TaskView(ds, name, {**t, "cohort_rule": rule})
            rows[-1][f"n_rule_{rule}"] = len(tr); rows[-1][f"events_rule_{rule}"] = int(tr.y.sum())
    ev["task_counts"] = rows
    common = ds.labels.index.intersection(olab.index)
    adults = ds.tab.index[ds.tab.age >= 18].intersection(common)
    ev["label_changes_adults"] = {}
    for c in ("depression", "ssri_use", "benzo_use", "antidep_use", "sleep_disorder", "sleep_abnormal"):
        a, b = olab.loc[adults, c].fillna(-1), ds.labels.loc[adults, c].fillna(-1)
        ev["label_changes_adults"][c] = {f"{int(i)}->{int(j)}": int(((a == i) & (b == j)).sum())
                                         for i in (-1, 0, 1) for j in (-1, 0, 1) if i != j and ((a == i) & (b == j)).any()}
    ad = ds.tab.age >= 18
    ev["availability_adults"] = {b: {"any_observed_pct": round(100 * float(ds.avail.loc[ad, b].mean()), 2),
                                     "all_observed_pct": round(100 * float(ds.tab.loc[ad, cols].notna().all(axis=1).mean()), 2),
                                     "reasons": ds.availability_reasons.loc[ad, b].astype(str).value_counts().to_dict()}
                                 for b, cols in ds.blocks.items()}
    wk = act.build_week_arrays()
    ev["minute_arrays"] = {"participants": int(len(wk["seqn"])), "finite_unknown_wear_minutes": int(np.isfinite(wk["x"][wk["wear"] == 4]).sum()),
                           "finite_nonwear_minutes": int(np.isfinite(wk["x"][wk["wear"] == 3]).sum()),
                           "qc_flagged_minutes": int((wk["qc"] == 1).sum()), "qc_unavailable_minutes": int((wk["qc"] == 255).sum()),
                           "legacy_x_reconstructed_exactly": None}
    with np.load(DATA_PROC / "legacy_v1" / "mims_2013.npz") as z:
        lx = act.legacy_x(wk)
        ev["minute_arrays"]["legacy_x_reconstructed_exactly"] = bool(np.array_equal(np.nan_to_num(lx, nan=-9), np.nan_to_num(z["x"], nan=-9)))
    f = ds.act_feats
    ev["actigraphy_features"] = {
        "version": act.ACT_FEATURE_VERSION, "IS_obs": q(f.IS_obs), "IS_obs_above_1": int((f.IS_obs > 1 + 1e-9).sum()),
        "IS_balanced": q(f.IS_balanced), "IV_obs": q(f.IV_obs), "IV_n_pairs": q(f.IV_n_pairs), "RA_mims": q(f.RA_mims),
        "M10_mims": q(f.M10_mims), "L5_mims": q(f.L5_mims), "legacy_IS_above_1": int((ofeat.IS > 1 + 1e-5).sum()),
        "predictor_missing_pct": {c: round(100 * float(f[c].isna().mean()), 2) for c in act.ACT_PREDICTORS},
        "sleep_eligible_windows": f.sleep_n_eligible_windows.value_counts().sort_index().to_dict(),
        "sleep_mainbout_windows": f.sleep_mainbout_n_windows.value_counts().sort_index().to_dict()}
    cm = common.intersection(f.index)
    ev["sleep_timing_old_vs_new"] = {
        "definition": "legacy = calendar-day circular centroids averaged LINEARLY (log units elsewhere); v2 = six noon-to-noon "
                      "windows, valid-signal sleep, circular weekly mean; main-bout = longest merged bout >= 180 min",
        "legacy_mean_vs_v2_centroid_mean_min": q(dist(ofeat.loc[cm, "sleep_mid_mean"], f.loc[cm, "sleep_centroid_mean_min"])),
        "v2_centroid_vs_mainbout_mean_min": q(dist(f.sleep_centroid_mean_min, f.sleep_mainbout_mid_mean_min)),
        "legacy_sd_vs_v2_circular_sd_abs_min": q(np.abs(ofeat.loc[cm, "sleep_mid_sd"] - f.loc[cm, "sleep_centroid_sd_min"])),
        "legacy_vs_v2_sleep_min_per_day_abs": q(np.abs(ofeat.loc[cm, "sleep_min_per_day"] - f.loc[cm, "sleep_min_per_day"]))}
    fc = load_features(); raw = {}
    sentinel = {}
    for b in fc["blocks"].values():
        for v in b["vars"]:
            if "file" in v and v.get("na"):
                if v["file"] not in raw:
                    raw[v["file"]] = read_xpt(v["file"]).drop_duplicates("SEQN").set_index("SEQN")
                s = raw[v["file"]][v["col"]].reindex(ds.tab.index)
                bad = s.isin(fc["na_sets"][v["na"]])
                sentinel[v["name"]] = {"raw_special_n": int(bad.sum()), "surviving_n": int(ds.tab.loc[bad, v["name"]].notna().sum())}
    ev["sentinel_audit"] = sentinel
    ev["sentinels_surviving_total"] = int(sum(x["surviving_n"] for x in sentinel.values()))
    flow = pd.read_csv(DATA_PROC / "dataset" / "cohort_flow.csv")
    ev["cohort_flow_primary"] = flow[flow.rule == "primary_qc"].to_dict("records")
    out = OUTPUTS / "scientific_audit" / "rebuild_v2_validation.json"
    pv.atomic_write_text(out, json.dumps(pv.jsonable(ev), indent=2, allow_nan=True) + "\n")
    print(out)
    print(pd.DataFrame(rows)[["task", "legacy_n", "legacy_events", "v2_n", "v2_events", "n_rule_legacy", "n_rule_wake_qc"]].to_string(index=False))
    print(json.dumps({k: ev[k] for k in ("label_changes_adults", "minute_arrays", "sentinels_surviving_total",
                                          "persistence_round_trip_identical")}, indent=1))
    print(json.dumps(ev["sleep_timing_old_vs_new"], indent=1))
    print("IS>1 legacy:", ev["actigraphy_features"]["legacy_IS_above_1"], "v2:", ev["actigraphy_features"]["IS_obs_above_1"])


if __name__ == "__main__":
    main()
