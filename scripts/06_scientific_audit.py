"""Read-only scientific diagnostics. Writes only the requested audit JSON.

Usage: .venv/bin/python scripts/06_scientific_audit.py
No downloads, training, cache rebuilds, or modification of existing run artifacts.

Post-remediation note: this script documents the LEGACY v1 caches (column names IS, sleep_mid_mean, ...). It now reads
them from data_proc/legacy_v1/ by default and writes evidence_rerun.json, so the historical
outputs/scientific_audit/evidence.json is never overwritten. Rebuilt v2 data are validated by
scripts/07_validate_rebuild.py.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pat_mm import report, metrics
from pat_mm.config import load_config, load_features
from pat_mm.data.dataset import Dataset, TaskView
from pat_mm.data.features import block_availability
from pat_mm.data.nhanes_io import read_xpt
from pat_mm.paths import ROOT, DATA_PROC, OUTPUTS


def circ(a, axis=-1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = np.nanmean(np.exp(2j * np.pi * a / 1440), axis=axis)
    r = np.abs(z)
    mean = np.angle(z) % (2 * np.pi) * 1440 / (2 * np.pi)
    sd = np.sqrt(-2 * np.log(np.minimum(1, r))) * 1440 / (2 * np.pi)
    return np.where(r > 1e-10, mean, np.nan), np.where(r > 1e-10, sd, np.nan)


def centers(w, start, count):
    a = w[:, start:start + count * 1440].reshape(len(w), count, 1440) == 2
    phase = np.exp(2j * np.pi * (np.arange(1440) + start) / 1440)
    n = a.sum(axis=2)
    z = (a * phase).sum(axis=2) / np.maximum(n, 1)
    return np.where((n > 0) & (np.abs(z) > 1e-10), np.angle(z) % (2 * np.pi) * 1440 / (2 * np.pi), np.nan)


def dist(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 720) % 1440 - 720)


def quantiles(a):
    a = np.asarray(a); a = a[np.isfinite(a)]
    return dict(zip(["n", "median", "p90", "p95", "max"],
                    [len(a), *np.quantile(a, [.5, .9, .95, 1]).tolist()])) if len(a) else {"n": 0}


LEGACY = DATA_PROC / "legacy_v1"


def audit(base: Path = LEGACY):
    cfg = load_config("outputs/scientific_audit/baseline_pre_implementation/experiment_v1.yaml")
    fc = load_features("outputs/scientific_audit/baseline_pre_implementation/features_v1.yaml")
    cdir = base / "dataset"; meta = json.loads((cdir / "meta.json").read_text())
    tab, yy, ff = [pd.read_parquet(cdir / f"{n}.parquet") for n in ("tab", "labels", "act_feats")]
    with np.load(base / "mims_2013.npz") as z:
        order = pd.Index(z["seqn"]).get_indexer(tab.index)
        if (order < 0).any():
            raise ValueError("processed IDs absent from minute cache")
        ds = Dataset(tab, yy, z["x"][order], z["wear"][order], ff, meta["blocks"], meta["kinds"],
                     meta["tiers"], block_availability(tab, meta["blocks"]))
    evidence = {"audit_date": datetime.now(ZoneInfo("Europe/Athens")).date().isoformat(), "n_valid_wear": len(ds), "tab_shape": list(ds.tab.shape),
                "tasks": [TaskView(ds, name, spec).summary() for name, spec in cfg["tasks"].items()],
                "l2_n_variables": sum(len(ds.blocks[b]) for b in cfg["block_sets"]["l2_blocks"]),
                "complete_case_all_variables": int(ds.tab.notna().all(axis=1).sum())}
    evidence["missingness"] = {}
    for name, mask in [("all_valid_wear", np.ones(len(ds), bool)),
                       ("adults", ds.tab.age.to_numpy() >= 18),
                       ("depression", np.isin(np.arange(len(ds)), TaskView(ds, "depression", cfg["tasks"]["depression"]).rows))]:
        t = ds.tab.loc[mask]
        evidence["missingness"][name] = {b: {"n": len(t), "any_available_n": int(t[cols].notna().any(axis=1).sum()),
            "all_available_n": int(t[cols].notna().all(axis=1).sum()),
            "per_variable_missing_fraction": t[cols].isna().mean().to_dict()} for b, cols in ds.blocks.items()}
    raw_cache = {}
    def raw(name):
        if name not in raw_cache:
            raw_cache[name] = read_xpt(name)
        return raw_cache[name]
    removed = {}
    for block in fc["blocks"].values():
        for v in block["vars"]:
            if "file" in v and v.get("na"):
                s = raw(v["file"]).set_index("SEQN")[v["col"]].reindex(ds.tab.index)
                bad = s.isin(fc["na_sets"][v["na"]])
                removed[v["name"]] = {"raw_special_n": int(bad.sum()), "surviving_nonmissing_n": int(ds.tab.loc[bad, v["name"]].notna().sum())}
    evidence["configured_sentinel_audit"] = removed
    rx, drug = raw("RXQ_RX_H"), raw("RXQ_DRUG")
    u = rx[(rx.RXDUSE == 1) & ~rx.RXDDRGID.isin(drug.RXDDRGID)]
    adults = ds.tab.index[ds.tab.age >= 18]
    unknown_adults = np.intersect1d(u.SEQN.unique(), adults)
    evidence["medication_unknown"] = {"raw_rows": len(u), "raw_participants": int(u.SEQN.nunique()),
        "adult_cohort_rows": int(u.SEQN.isin(adults).sum()), "adult_cohort_participants": len(unknown_adults),
        "coded_ssri_negative": int((ds.labels.loc[unknown_adults, "ssri_use"] == 0).sum()),
        "coded_benzo_negative": int((ds.labels.loc[unknown_adults, "benzo_use"] == 0).sum())}
    f = ds.act_feats
    evidence["actigraphy"] = {"is_above_one_n": int((f.IS > 1 + 1e-5).sum()), "is_max": float(f.IS.max()),
        "iv_max": float(f.IV.max()), "sleep_linear_sd_over_360_n": int((f.sleep_mid_sd > 360).sum()),
        "finite_signal_unknown_wear_minutes": int(((ds.act_wear == 4) & np.isfinite(ds.act_x)).sum()),
        "finite_signal_nonwear_minutes": int(((ds.act_wear == 3) & np.isfinite(ds.act_x)).sum())}
    calendar = centers(ds.act_wear, 0, 7); noon = centers(ds.act_wear, 720, 6)
    cm, cs = circ(calendar); nm, ns = circ(noon)
    evidence["sleep_window_sensitivity"] = {
        "definition": "all predicted sleep minutes; six complete noon windows; circular aggregation; no QC filtering or main-bout selection",
        "calendar_linear_vs_calendar_circular_mean_minutes": quantiles(dist(f.sleep_mid_mean, cm)),
        "calendar_circular_vs_noon_circular_mean_minutes": quantiles(dist(cm, nm)),
        "current_mean_vs_noon_mean_minutes": quantiles(dist(f.sleep_mid_mean, nm)),
        "current_sd_vs_noon_circular_sd_minutes": quantiles(np.abs(f.sleep_mid_sd - ns))}
    with np.load(base / "mims_2013.npz") as z:
        seqn = z["seqn"]; xx = z["x"]
        dd = raw("DEMO_H").set_index("SEQN").reindex(seqn)
        phq = raw("DPQ_H").set_index("SEQN")[[f"DPQ0{i}0" for i in range(1, 10)]]
        complete = phq.isin([0, 1, 2, 3]).all(axis=1).reindex(seqn).fillna(False)
        evidence["cohort_flow"] = {"complete_week_rows": len(seqn), "adults_before_wear_rule": int((dd.RIDAGEYR >= 18).sum()),
            "raw_demo_adults": int((raw("DEMO_H").RIDAGEYR >= 18).sum()),
            "adult_complete_phq_before_wear_rule": int(((dd.RIDAGEYR >= 18) & complete).sum()),
            "passing_wear_rule": int((((~np.isnan(xx)).reshape(len(xx), 7, 1440).sum(axis=2) >= 600).sum(axis=1) >= 4).sum())}
    evidence["survey_columns"] = {n: [c for c in raw(n) if c.startswith("WT") or c in ("SDMVSTRA", "SDMVPSU")]
        for n in ("DEMO_H", "GLU_H", "PFAS_H", "PHTHTE_H", "SSSNFL_H", "SSKL_H", "DR1TOT_H")}
    evidence["smoke"] = {}
    rd = OUTPUTS / "smoke"
    if (rd / "logs/jobs.jsonl").exists():
        jobs = pd.read_json(rd / "logs/jobs.jsonl", lines=True)
        evidence["smoke"]["finetune_jobs"] = jobs[jobs.arm.str.startswith("l5")][
            ["task", "repeat", "fold", "n_train", "n_test", "test_auroc", "epochs_run", "history_val_auc"]].to_dict("records")
        evidence["smoke"]["metrics"] = []
        for task in cfg["tasks"]:
            for arm in ["l2_tab__hgb", "l4_probe_S__lr", "l5_ft_S__mlp", "ens_l2_ftS"]:
                d = report.load_preds(rd, task, arm)
                if d.empty:
                    continue
                pooled = metrics.summarize(d.y.to_numpy(), d.p.to_numpy())
                per_fold = [{"fold": int(fold), "auroc": metrics.auroc(sub.y, sub.p),
                    "mean_p": float(sub.p.mean()), "pos": int(sub.y.sum()), "n": len(sub)} for fold, sub in d.groupby("fold")]
                evidence["smoke"]["metrics"].append({"task": task, "arm": arm, **pooled,
                    "mean_prediction": float(d.p.mean()), "folds": per_fold,
                    "fold_pair_weighted_auroc": float(np.average([f["auroc"] for f in per_fold], weights=[f["pos"] * (f["n"] - f["pos"]) for f in per_fold]))})
    evidence["sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [ROOT / "configs/experiment.yaml", ROOT / "configs/features.yaml", base / "dataset/meta.json",
                  base / "mims_2013.npz",
                  base / "dataset/tab.parquet", base / "dataset/labels.parquet", base / "dataset/act_feats.parquet",
                  *sorted((ROOT / "weights").glob("*.h5"))]}
    evidence["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for pattern in ("pat_mm/**/*.py", "scripts/*.py", "tests/*.py", "configs/*.yaml", "docs/*.md")
        for p in sorted(ROOT.glob(pattern))}
    evidence["raw_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "data_raw/nhanes_2013").glob("*.xpt"))}
    return evidence


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUTS / "scientific_audit/evidence_rerun.json")
    ap.add_argument("--base", type=Path, default=LEGACY, help="directory holding the legacy dataset/ and mims_2013.npz")
    args = ap.parse_args()
    if args.output.resolve() == (OUTPUTS / "scientific_audit/evidence.json").resolve():
        raise SystemExit("refusing to overwrite the historical audit evidence.json")
    data = audit(args.base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(args.output)
