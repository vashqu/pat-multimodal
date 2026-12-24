"""Post hoc contrasts requested in the pre-submission review (paper/tmlr_review_2026-12-23.md: M2, M4, M5, M8).

Reads stored predictions only. Fits no model, encodes nothing. Writes to outputs/review_contrasts_v1/.
EVERYTHING HERE IS POST HOC: the contrasts were chosen after all earlier results had been read.

  F  stack and token fusion vs the logistic models (M2)                -> F_fusion_contrasts.csv
  D  activity on top of age + sex; SES on top of age + sex (M5)        -> D_demographic_increments.csv
  Q  Q4 checks: decoded-covariate gap, DiD on the d' scale (M4)        -> Q_decoded_gap.csv, Q_did_scales.csv
  S  survey-design intervals for depression (M8)                       -> S_design_intervals.csv
  M  depression contrasts scored without SSRI users (m1)               -> M_no_ssri_contrasts.csv
  A  as M, without users of any antidepressant                         -> A_no_antidep_contrasts.csv

    PYTHONPATH=. .venv/bin/python scripts/25_review_contrasts.py [--n-boot 10000] [--sections F,D,Q,S]
"""
import argparse
import hashlib
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from pat_mm import exploratory as E
from pat_mm import exploratory_c as C
from pat_mm import metrics as M
from pat_mm.paths import DATA_PROC, OUTPUTS, ROOT
from pat_mm.provenance import atomic_write_text

ap = argparse.ArgumentParser()
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sections", default="F,D,Q,S", help="independent; may be run as separate processes in parallel")
a = ap.parse_args()
SECTIONS = a.sections.split(",")
B = a.n_boot
TAG = "" if B >= 10000 else f"__PROVISIONAL_nboot{B}"

V3, GPU, PLANC = OUTPUTS / "scientific_main_v3", OUTPUTS / "scientific_gpu_v1_merged", OUTPUTS / "exploratory_c_v1"
OUT = OUTPUTS / "review_contrasts_v1"
OUT.mkdir(parents=True, exist_ok=True)
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
RUN = {"l0_demo__lr": V3, "l1_ses__lr": V3, "l2_tab__lr": V3, "l2_tab__hgb": GPU, "l3_act__lr": V3, "l3_demo_act__lr": V3,
       "l3_tab_act__lr": V3, "l4_probe_demo_S__lr": V3, "l4_probe_tab_S__lr": V3, "l4_probe_tab_L__lr": GPU,
       "l4_probe_L__lr": GPU, "l6_stack_S": GPU, "l7_mm_S": GPU}
_cache = {}


def P(task, arm):
    if (task, arm) not in _cache:
        _cache[task, arm] = E.load_checked(RUN[arm], task, arm)
    return _cache[task, arm]


def save(df, name):
    atomic_write_text(OUT / f"{name}{TAG}.csv", df.to_csv(index=False))
    print(f"wrote {name}{TAG}.csv ({len(df)} rows)", flush=True)


def rows_for(pairs, family):
    out = []
    for t in TASKS:
        for x, y in pairs:
            out.append({"family": family, "task": t, "arm_a": x, "run_a": RUN[x].name, "arm_b": y, "run_b": RUN[y].name,
                        **E.contrast(P(t, x), P(t, y), n_boot=B, seed=a.seed)})
    df = E.add_holm(pd.DataFrame(out))
    df["multiplicity_note"] = f"Holm over the {len(df)} rows of family {family} (bootstrap p; descriptive, post hoc)"
    return df


# Folds must be identical across runs, and the shared reference arm must reproduce, before any cross-run pairing.
g1 = E.check_cross_run_pairing(V3, GPU, TASKS)
print(f"cross-run gate ok: max |dp| = {g1.max_abs_dp_cal.max():.1e}", flush=True)

# F: the fusion arms have one repeat, so the frozen label rule caps every F row at 'uncertain'.
if "F" in SECTIONS:
    FUSION = ["l6_stack_S", "l7_mm_S"]
    LOGISTIC = ["l2_tab__lr", "l3_tab_act__lr", "l4_probe_tab_S__lr", "l4_probe_tab_L__lr"]
    save(rows_for([(x, y) for x in FUSION for y in LOGISTIC] + [("l2_tab__hgb", "l2_tab__lr")], "F"), "F_fusion_contrasts")

# D
if "D" in SECTIONS:
    save(rows_for([("l3_demo_act__lr", "l0_demo__lr"), ("l4_probe_demo_S__lr", "l0_demo__lr"), ("l1_ses__lr", "l0_demo__lr")],
                  "D"), "D_demographic_increments")

# Q: plan C fold checkpoints (all arms refit in one run)
if "Q" in SECTIONS:
    parts = [pickle.load(open(PLANC / "folds" / f"r{r}_f{f}.pkl", "rb")) for r in range(5) for f in range(5)]
    C2 = pd.concat([p["c2"] for p in parts], ignore_index=True)
    C3 = pd.concat([p["c3"] for p in parts], ignore_index=True)
    frames = {f"{rep}|{v}": C2[(C2.rep == rep) & (C2.variant == v)].drop(columns=["rep", "variant"]).assign(p_raw=np.nan)
              for rep in C.REPS for v in ("raw", "res_all")}
    frames.update({f"{rep}|decoded": C3[C3.rep == rep].drop(columns=["rep"]).assign(p_raw=np.nan) for rep in C.REPS})
    obs, bt = C.joint_auroc_boot(frames, B, seed=24)
    dprime = lambda auc: np.sqrt(2) * norm.ppf(auc)
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    gap_rows, did_rows = [], []
    for pat in ("PAT_L", "PAT_S"):
        gap = lambda v, k: v[f"{pat}|{k}"] - v[f"HAND|{k}"]
        c = E.contrast(frames[f"{pat}|decoded"], frames["HAND|decoded"], n_boot=B, seed=24)
        for name, f in {"raw gap": lambda v: gap(v, "raw"), "decoded-covariate gap": lambda v: gap(v, "decoded"),
                        "decoded gap minus raw gap": lambda v: gap(v, "decoded") - gap(v, "raw")}.items():
            lo, hi = ci(f(bt))
            gap_rows.append({"pat": pat, "quantity": name, "value": f(obs), "lo": lo, "hi": hi,
                             "cvt_p_approx": c["cvt_p_approx"] if name == "decoded-covariate gap" else np.nan})
        for scale, g in {"AUROC": lambda x: x, "d_prime": dprime}.items():
            f = lambda v: (g(v[f"{pat}|res_all"]) - g(v["HAND|res_all"])) - (g(v[f"{pat}|raw"]) - g(v["HAND|raw"]))
            lo, hi = ci(f(bt))
            did_rows.append({"pat": pat, "scale": scale, "gap_raw": g(obs[f"{pat}|raw"]) - g(obs["HAND|raw"]),
                             "gap_residual": g(obs[f"{pat}|res_all"]) - g(obs["HAND|res_all"]), "did": f(obs), "lo": lo, "hi": hi})
    share = [{"rep": rep, "share_removed_auroc": (obs[f"{rep}|raw"] - obs[f"{rep}|res_all"]) / (obs[f"{rep}|raw"] - .5),
              "share_removed_dprime": 1 - dprime(obs[f"{rep}|res_all"]) / dprime(obs[f"{rep}|raw"])} for rep in C.REPS]
    save(pd.DataFrame(gap_rows), "Q_decoded_gap")
    save(pd.DataFrame(did_rows), "Q_did_scales")
    save(pd.DataFrame(share), "Q_share_scales")

# S: resample PSUs within strata (Rao-Wu), unweighted and with the MEC weight, for the depression contrasts.
if "S" in SECTIONS:
    design = pd.read_parquet(DATA_PROC / "dataset" / "survey_design_full.parquet")
    design = (design if design.index.name == "SEQN" else design.set_index("SEQN")).assign(ONE=1.0)
    S = [("primary", "l3_tab_act__lr", "l2_tab__lr"), ("primary", "l4_probe_tab_S__lr", "l2_tab__lr"),
         ("primary", "l6_stack_S", "l2_tab__hgb"), ("primary", "l7_mm_S", "l2_tab__hgb"), ("primary", "l7_mm_S", "l6_stack_S"),
         ("exploratory", "l4_probe_tab_L__lr", "l2_tab__lr"), ("exploratory", "l4_probe_L__lr", "l3_act__lr")]
    rows = []
    for status, x, y in S:
        da, db, _ = E.paired_on_common(P("depression", x), P("depression", y))
        c = E.contrast(da, db, n_boot=B, seed=a.seed)
        ids = np.unique(da.seqn)
        row = {"status": status, "arm_a": x, "arm_b": y, "n_repeats": c["n_repeats"], "d_auroc": c["d_auroc"],
               "participant_lo": c["d_auroc_lo"], "participant_hi": c["d_auroc_hi"], "p_bootstrap": c["p_centered_approx"],
               "cvt_lo": c["cvt_lo"], "cvt_hi": c["cvt_hi"], "cvt_p_approx": c["cvt_p_approx"]}
        for tag, col in (("psu", "ONE"), ("weighted", "WTMEC2YR")):
            draw, w = M.rao_wu_replicates(design, ids, col, a.seed)
            d = M.compare_cv(da, db, n_boot=B, seed=a.seed, weights=w, replicate_weights=draw)
            row.update({f"{tag}_d_auroc": d["d_auroc"], f"{tag}_lo": d["d_auroc_lo"], f"{tag}_hi": d["d_auroc_hi"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    pr = df.status == "primary"
    df.loc[pr, "p_holm_bootstrap"] = M.holm(df.loc[pr, "p_bootstrap"])
    df.loc[pr, "p_holm_cvt"] = M.holm(df.loc[pr, "cvt_p_approx"])
    save(df, "S_design_intervals")

# M, A: same stored models, scored only on participants known not to take the drug. The models were still TRAINED with users.
for sec, col, pop, name in (("M", "ssri_use", "no SSRI users", "M_no_ssri_contrasts"),
                            ("A", "antidep_use", "no antidepressant users", "A_no_antidep_contrasts")):
    if sec not in SECTIONS:
        continue
    lab = pd.read_parquet(DATA_PROC / "dataset" / "labels.parquet")
    lab = lab.loc[np.unique(P("depression", "l2_tab__lr").seqn), [col, "depression"]]
    keep = lab.index[lab[col] == 0]
    print(lab.groupby(col, dropna=False).depression.agg(["size", "sum", "mean"]).round(4).to_string(), flush=True)
    rows = []
    for x, y in [("l3_tab_act__lr", "l2_tab__lr"), ("l4_probe_tab_S__lr", "l2_tab__lr"), ("l4_probe_tab_L__lr", "l2_tab__lr"),
                 ("l4_probe_L__lr", "l3_act__lr"), ("l3_demo_act__lr", "l0_demo__lr"), ("l4_probe_demo_S__lr", "l0_demo__lr")]:
        da, db = (P("depression", m) for m in (x, y))
        rows.append({"population": pop, "arm_a": x, "arm_b": y,
                     **E.contrast(da[da.seqn.isin(keep)], db[db.seqn.isin(keep)], n_boot=B, seed=a.seed)})
    save(pd.DataFrame(rows), name)

sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
atomic_write_text(OUT / f"provenance_{''.join(SECTIONS)}{TAG}.json", json.dumps({
    "script_sha256": sha("scripts/25_review_contrasts.py"), "metrics_sha256": sha("pat_mm/metrics.py"),
    "exploratory_sha256": sha("pat_mm/exploratory.py"), "exploratory_c_sha256": sha("pat_mm/exploratory_c.py"),
    "n_boot": B, "seed": a.seed, "status": "post hoc; stored predictions only; no fits",
    "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
