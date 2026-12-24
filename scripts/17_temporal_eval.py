"""TV1 step 3: verify prediction locks, unlock 2011-12 labels, evaluate (plan §5-§6).

Plan: docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md. Outputs: outputs/temporal_2011_v1/TV1_*.csv + provenance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm import exploratory as E, metrics as M, provenance as pv       # noqa: E402
from pat_mm.config import load_config                                     # noqa: E402
from pat_mm.paths import OUTPUTS, ROOT                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--preds", default="preds")
a = ap.parse_args()
TAG = "" if a.n_boot >= 10000 and a.preds == "preds" else f"__PROVISIONAL_nboot{a.n_boot}_{a.preds}"

OUT, V3, GPU = OUTPUTS / "temporal_2011_v1", OUTPUTS / "scientific_main_v3", OUTPUTS / "scientific_gpu_v1_merged"
PRED = OUT / a.preds
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
LAB_COL = {"depression": "depression", "ssri": "ssri_use", "benzo": "benzo_use", "sleep_disorder": "sleep_disorder",
           "sleep_abnormal": "sleep_abnormal"}
ARMS = ["l0_demo__lr", "l1_ses__lr", "l2_tab__lr", "l2_tab__hgb", "l3_act__lr", "l3_tab_act__lr",
        "l4_probe_S__lr", "l4_probe_tab_S__lr", "l4_probe_L__lr", "l4_probe_tab_L__lr"]
CONTRASTS = [("V-C1", "l3_tab_act__lr", "l2_tab__lr"), ("V-C2", "l4_probe_tab_S__lr", "l2_tab__lr"),
             ("V-E1", "l4_probe_S__lr", "l3_act__lr"),
             # PAT-L addendum (docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md), exploratory
             ("V-E2", "l4_probe_tab_L__lr", "l2_tab__lr"), ("V-E3", "l4_probe_L__lr", "l3_act__lr")]
PAT_CAVEAT = "PAT Set B pretraining included 2011-12 actigraphy (unlabelled): may be optimistic"


def verify_lock(name):
    lock = pv.read_json(PRED / name)
    bad = [f for f, h in lock.items() if pv.sha256_file(PRED / f) != h]
    if bad:
        raise SystemExit(f"LOCK VIOLATION ({name}): {bad}")
    return lock


def frame(p, seqn, y):
    return pd.DataFrame({"repeat": 0, "fold": 0, "seqn": seqn, "y": y, "p_cal": p})


LABEL_NONE_DECREASE = f"{E.LABEL_NONE} (decrease)"


def crit_label(c1_dir: int, c2_dir: int) -> str:
    """Plan §5, verbatim rule. c*_dir: +1 favours A, -1 favours B, 0 neither.
    both favour A -> evidence; exactly one favours A -> uncertain; neither -> no demonstrated improvement,
    with a decrease suffix only when both criteria agree on a decrease."""
    fav = int(c1_dir > 0) + int(c2_dir > 0)
    if fav == 2:
        return E.LABEL_IMPROVE
    if fav == 1:
        return E.LABEL_UNCERTAIN
    return LABEL_NONE_DECREASE if (c1_dir < 0 and c2_dir < 0) else E.LABEL_NONE


def label_class(lbl: str) -> str:
    return str(lbl).split(" (")[0]


def has_arm(run: Path, t: str, an: str) -> bool:
    return any((run / "preds" / t / an).glob("r*_f*.parquet"))


def dev_runs(t: str, a_arm: str, b_arm: str) -> tuple[Path, Path]:
    """2013-14 predictions for a development contrast: one run holding both arms if possible (v3 first), else
    v3/GPU-merged cross-run pairing (D16 amendment 3; paired_on_common asserts identical repeat/fold/seqn/y)."""
    for run in (V3, GPU):
        if has_arm(run, t, a_arm) and has_arm(run, t, b_arm):
            return run, run
    ra = V3 if has_arm(V3, t, a_arm) else GPU
    rb = V3 if has_arm(V3, t, b_arm) else GPU
    return ra, rb


def main():
    cfg = load_config(V3 / "config_snapshot.yaml")
    main_lock = verify_lock("LOCK_main.json")
    sub_lock = verify_lock("LOCK_sub.json") if (PRED / "LOCK_sub.json").exists() else {}
    bp = pv.read_json(OUT / "audit" / "build_provenance.json")
    lf = OUT / "data" / "LOCKED_val_labels_true.parquet"
    if pv.sha256_file(lf) != bp["locked_sha256"]["LOCKED_val_labels_true.parquet"]:
        raise SystemExit("locked label file changed since build")
    truth = pd.read_parquet(lf)

    perf, cons, cal = [], [], []
    for t in TASKS:
        preds = {an: pd.read_parquet(PRED / f"main__{t}__{an}.parquet") for an in ARMS}
        seqn = preds["l2_tab__lr"].seqn.to_numpy()
        for an, d in preds.items():
            if not np.array_equal(d.seqn.to_numpy(), seqn):
                raise SystemExit(f"participant order differs: {t} {an}")
        y = truth.loc[seqn, LAB_COL[t]].to_numpy()
        if np.isnan(y).any():
            raise SystemExit(f"{t}: unascertained label among validation rows")
        y = y.astype(int)
        for an, d in preds.items():
            agg = M.aggregate_cv(frame(d.p_cal.to_numpy(), seqn, y), n_boot=a.n_boot, seed=0)
            cs = M.calibration_summary(y, d.p_cal.to_numpy())
            try:
                dev_auc = M.aggregate_cv(E.load_checked(V3 if has_arm(V3, t, an) else GPU, t, an))["auroc"]
            except Exception:
                dev_auc = np.nan
            perf.append({"task": t, "arm": an, "n": len(y), "events": int(y.sum()), "prevalence": float(y.mean()),
                         "auroc_val": agg["auroc"], "auroc_val_lo": agg.get("auroc_lo"), "auroc_val_hi": agg.get("auroc_hi"),
                         "auroc_dev_cv": dev_auc, "auroc_drop": dev_auc - agg["auroc"],
                         "brier": M.brier(y, d.p_cal.to_numpy()),
                         "calibration_intercept": cs["calibration_intercept"], "calibration_slope": cs["calibration_slope"],
                         "mean_prediction": cs["mean_prediction"], "observed_prevalence": cs["prevalence"],
                         "caveat": PAT_CAVEAT if "probe" in an else ""})
        for cid, A, B in CONTRASTS:
            c = M.compare_cv(frame(preds[A].p_cal.to_numpy(), seqn, y), frame(preds[B].p_cal.to_numpy(), seqn, y),
                             n_boot=a.n_boot, seed=0)
            row = {"contrast": cid, "task": t, "arm_a": A, "arm_b": B, "n": len(y), "events": int(y.sum()),
                   "auroc_a": c["auroc_a"], "auroc_b": c["auroc_b"], "d_auroc": c["d_auroc"],
                   "d_auroc_lo": c.get("d_auroc_lo"), "d_auroc_hi": c.get("d_auroc_hi"),
                   "p_centered_approx": c.get("d_auroc_p_centered_approx"), "n_valid_boot": c.get("n_valid_boot_auroc"),
                   "family": "primary" if (t == "depression" and cid in ("V-C1", "V-C2")) else
                             ("exploratory" if cid.startswith("V-E") else "secondary"),
                   "caveat": PAT_CAVEAT if "probe" in A else ""}
            fa, fb = f"sub__{t}__{A}.npz", f"sub__{t}__{B}.npz"
            if fa in sub_lock and fb in sub_lock:
                za, zb = np.load(PRED / fa), np.load(PRED / fb)
                if not (np.array_equal(za["seqn"], seqn) and np.array_equal(zb["seqn"], seqn)
                        and np.array_equal(za["sub_ids_digest"], zb["sub_ids_digest"])):
                    raise SystemExit(f"subsample refits not paired: {t} {cid}")
                dd = np.array([M.auroc(y, pa) - M.auroc(y, pb) for pa, pb in zip(za["p_cal"], zb["p_cal"])])
                row.update(sub_n=len(dd), sub_n_positive=int((dd > 0).sum()), sub_n_negative=int((dd < 0).sum()),
                           sub_d_median=float(np.median(dd)), sub_d_p05=float(np.percentile(dd, 5)),
                           sub_d_p95=float(np.percentile(dd, 95)))
            cons.append(row)
    perf, cons = pd.DataFrame(perf), pd.DataFrame(cons)

    # multiplicity: Holm over the primary family (depression V-C1, V-C2)
    prim = cons.family == "primary"
    cons["p_holm_primary"] = np.nan
    cons.loc[prim, "p_holm_primary"] = M.holm(cons.loc[prim, "p_centered_approx"].to_numpy())
    labels = []
    for _, r in cons.iterrows():
        if r.family == "primary":
            c1 = (np.sign(r.d_auroc) if r.p_holm_primary < 0.05 else 0)
        else:
            c1 = 1 if r.d_auroc_lo > 0 else (-1 if r.d_auroc_hi < 0 else 0)
        if "sub_n" in r and np.isfinite(r.get("sub_n", np.nan)):
            n = r.sub_n
            c2 = 1 if r.sub_n_positive >= 0.95 * n else (-1 if r.sub_n_negative >= 0.95 * n else 0)
        else:
            c2 = 0
        labels.append({"criterion1_dir": int(c1), "criterion2_dir": int(c2), "label": crit_label(int(c1), int(c2))})
    cons = pd.concat([cons, pd.DataFrame(labels)], axis=1)

    # development labels for agreement (same estimand/rule as the main reports; 10k bootstrap, cvt)
    dev_rows = []
    for t in TASKS:
        for cid, A, B in CONTRASTS:
            try:
                ra, rb = dev_runs(t, A, B)
                c = E.contrast(E.load_checked(ra, t, A), E.load_checked(rb, t, B), n_boot=a.n_boot)
                # same two criteria as the reports (bootstrap CI; corrected repeated-CV t), mapped through the
                # TV1 label rule so that "replicates" compares like with like; dev_label is the reported label
                d1 = 1 if c["d_auroc_lo"] > 0 else (-1 if c["d_auroc_hi"] < 0 else 0)
                d2 = (int(np.sign(c["cvt_mean_fold_diff"])) if (np.isfinite(c["cvt_p_approx"]) and c["cvt_p_approx"] < 0.05
                                                                and c["n_repeats"] >= 2) else 0)
                dev_rows.append({"contrast": cid, "task": t, "dev_d_auroc": c["d_auroc"], "dev_lo": c["d_auroc_lo"],
                                 "dev_hi": c["d_auroc_hi"], "dev_cvt_p": c["cvt_p_approx"], "dev_label": c["label"],
                                 "dev_label_tv1_rule": crit_label(d1, d2),
                                 "dev_runs": ra.name if ra == rb else f"{ra.name} x {rb.name} (D16 amendment 3)"})
            except Exception as e:
                dev_rows.append({"contrast": cid, "task": t, "dev_label": f"unavailable: {e}"})
    cons = cons.merge(pd.DataFrame(dev_rows), on=["contrast", "task"], how="left")
    cons["dev_label_note"] = np.where(cons.family == "primary",
                                      "development primary label in FINDINGS used Holm over C1-C5; this column uses the "
                                      "bootstrap+cvt rule", "")
    cons["replicates"] = cons.label.map(label_class) == cons.dev_label_tv1_rule.map(label_class)

    pv.atomic_write_text(OUT / f"TV1_performance{TAG}.csv", perf.to_csv(index=False))
    pv.atomic_write_text(OUT / f"TV1_contrasts{TAG}.csv", cons.to_csv(index=False))
    flow = pd.read_csv(OUT / "data" / "LOCKED_cohort_flow_val.csv")
    pv.atomic_write_text(OUT / f"TV1_cohort_flow_val{TAG}.csv", flow.to_csv(index=False))
    pv.atomic_write_json(OUT / f"provenance_eval{TAG}.json", {
        "plan_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"),
        "addendum_patl_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md"),
        "code_sha256": {p: pv.sha256_file(ROOT / p) for p in ("pat_mm/temporal.py", "scripts/17_temporal_eval.py")},
        "n_boot": a.n_boot, "main_lock_verified": len(main_lock), "sub_lock_verified": len(sub_lock)})
    print(cons[["contrast", "task", "d_auroc", "d_auroc_lo", "d_auroc_hi", "sub_n_positive", "label", "dev_label_tv1_rule", "replicates"]]
          .round(4).to_string())


if __name__ == "__main__":
    main()
