"""Exploratory plan A (docs/EXPLORATORY_PLAN_AB_2026-12-21.md, frozen). Read-only on all runs; writes only to
outputs/exploratory_a_v1/. EVERYTHING HERE IS EXPLORATORY.

  --sections A1,A2,A3,A4,A5   (A6 is scripts/14_exploratory_a6.py)
  --n-boot 10000 (final; any smaller value writes files tagged PROVISIONAL)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pat_mm import exploratory as E
from pat_mm.arms import resolve_arms, tabular_part
from pat_mm.config import load_config
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.provenance import atomic_write_text

ap = argparse.ArgumentParser()
ap.add_argument("--sections", default="A1,A2,A3,A4,A5")
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
SECTIONS = set(a.sections.split(","))
FINAL = a.n_boot >= 10000
TAG = "" if FINAL else f"__PROVISIONAL_nboot{a.n_boot}"

V3, GPU = OUTPUTS / "scientific_main_v3", OUTPUTS / "scientific_gpu_v1_merged"
OUT = OUTPUTS / "exploratory_a_v1"
OUT.mkdir(parents=True, exist_ok=True)
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
RUN = {"l2_tab__lr": V3, "l3_tab_act__lr": V3, "l3_act__lr": V3, "l4_probe_tab_S__lr": V3,
       "l4_probe_tab_L__lr": GPU, "l4_probe_L__lr": GPU, "l5_ft_L": GPU}
_cache = {}


def P(task, arm, run=None):
    k = (task, arm, str(run or RUN[arm]))
    if k not in _cache:
        _cache[k] = E.load_checked(run or RUN[arm], task, arm)
    return _cache[k]


def save(df, name):
    p = OUT / f"{name}{TAG}.csv"
    atomic_write_text(p, df.to_csv(index=False))
    print(f"  wrote {p.name} ({len(df)} rows)", flush=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# gate G1 is re-checked on every invocation (cheap); any failure raises before anything is computed
g1 = E.check_cross_run_pairing(V3, GPU, TASKS)
log(f"G1 ok: max |dp| = {g1.max_abs_dp_cal.max():.2e}")

# ------------------------------------------------------------------ A1
if "A1" in SECTIONS:
    log("A1 PAT vs hand-crafted")
    pairs = [("E-A1a", "l4_probe_tab_L__lr", "l3_tab_act__lr", "PAT-L probe vs hand-crafted, on top of L2 (cross-run)"),
             ("E-A1b", "l4_probe_L__lr", "l3_act__lr", "PAT-L probe vs hand-crafted, actigraphy alone (cross-run)"),
             ("E-A1c", "l5_ft_L", "l3_act__lr", "PAT-L fine-tuned vs hand-crafted, alone (cross-run, 1 repeat)"),
             ("E-A1d", "l4_probe_tab_L__lr", "l2_tab__lr", "PAT-L probe + L2 vs L2 (within gpu run)")]
    rows = []
    for t in TASKS:
        for cid, x, y, q in pairs:
            yrun = GPU if cid == "E-A1d" else RUN[y]
            c = E.contrast(P(t, x), P(t, y, yrun), n_boot=a.n_boot, seed=a.seed)
            rows.append({"family": "A1", "contrast": cid, "task": t, "arm_a": x, "run_a": RUN[x].name, "arm_b": y,
                         "run_b": yrun.name, "question": q, **c})
            log(f"  {t} {cid}: d={c['d_auroc']:+.4f} [{c['d_auroc_lo']:+.4f}, {c['d_auroc_hi']:+.4f}] "
                f"cvt p={c['cvt_p_approx']:.3f} -> {c['label']}")
    df = E.add_holm(pd.DataFrame(rows))
    df["multiplicity_note"] = "Holm over the 20 A1 rows (descriptive; exploratory family)"
    save(df, "A1_contrasts")

# ------------------------------------------------------------------ A2 + A3
CU_ARMS = ["l2_tab__lr", "l3_tab_act__lr", "l4_probe_tab_L__lr", "l3_act__lr", "l4_probe_L__lr"]
if "A2" in SECTIONS:
    log("A2 decision curves")
    curves, deltas = [], []
    for t in TASKS:
        dc = E.decision_curves({x: P(t, x) for x in CU_ARMS}, np.round(np.arange(0.02, 0.301, 0.01), 2))
        curves.append(dc.assign(task=t))
        for x in CU_ARMS[1:]:
            for r in E.delta_net_benefit(P(t, x), P(t, "l2_tab__lr"), [0.05, 0.10, 0.20], n_boot=a.n_boot, seed=a.seed):
                deltas.append({"family": "A2", "task": t, "arm_a": x, "arm_b": "l2_tab__lr", **r})
        log(f"  {t} done")
    save(pd.concat(curves, ignore_index=True), "A2_decision_curves")
    df = E.add_holm(pd.DataFrame(deltas))
    df["multiplicity_note"] = "Holm over all A2 delta-NB rows (descriptive)"
    df["inference"] = "conditional participant bootstrap; training variability excluded"
    save(df, "A2_delta_net_benefit")

if "A3" in SECTIONS:
    log("A3 operating points")
    rows = []
    for t in TASKS:
        for x in CU_ARMS:
            rows.append(E.operating_points(P(t, x)).assign(task=t, arm=x))
    df = pd.concat(rows, ignore_index=True)
    df["note"] = "ROC summary: threshold taken from each test fold's own ROC; not a validated decision threshold"
    save(df, "A3_operating_points")

# ------------------------------------------------------------------ A4
if "A4" in SECTIONS or "A5" in SECTIONS:
    cfg = load_config(V3 / "config_snapshot.yaml")
    ds = build_dataset(cfg, log=lambda *x: None)

if "A4" in SECTIONS:
    log("A4 subgroups")
    RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White", 4: "NH Black", 6: "NH Asian", 7: "Other/multi"}
    strata = {"sex=male": ds.tab.male == 1, "sex=female": ds.tab.male == 0}
    for k, v in RACE.items():
        strata[f"race3={v}"] = ds.tab.race3 == k
    cpairs = [("C1", "l3_tab_act__lr", "l2_tab__lr", V3), ("C2", "l4_probe_tab_S__lr", "l2_tab__lr", V3),
              ("E-A1a", "l4_probe_tab_L__lr", "l3_tab_act__lr", V3)]
    crow, arow, calrow = [], [], []
    min_n = cfg.get("report", {}).get("min_class_n", 20)
    for t in TASKS:
        for sname, mask in strata.items():
            ids = ds.tab.index[mask.fillna(False).to_numpy()]
            d0 = E.restrict_ids(P(t, "l2_tab__lr"), ids)
            n, ev = d0.seqn.nunique(), int(d0.drop_duplicates("seqn").y.sum())
            ok = ev >= min_n and n - ev >= min_n
            for x in ["l2_tab__lr", "l3_tab_act__lr", "l4_probe_tab_L__lr"]:
                dx = E.restrict_ids(P(t, x), ids)
                r = {"task": t, "stratum": sname, "arm": x, "n": n, "events": ev, "inferential": ok}
                agg = E.M.aggregate_cv(dx, n_boot=a.n_boot if ok else 0, seed=a.seed) if ev and n - ev else {}
                r.update({k: agg.get(k, np.nan) for k in ["auroc", "auroc_lo", "auroc_hi"]})
                arow.append(r)
                if x != "l3_tab_act__lr" and ev and n - ev:
                    calrow.append({"task": t, "stratum": sname, "arm": x, "n": n, "events": ev,
                                   **E.calibration_by_repeat(dx)})
            for cid, x, y, yrun in cpairs:
                base = {"family": "A4", "task": t, "stratum": sname, "contrast": cid, "arm_a": x, "arm_b": y,
                        "n": n, "events": ev, "inferential": ok}
                if not ok:
                    crow.append({**base, "status": f"descriptive only (< {min_n} per class)"}); continue
                c = E.contrast(E.restrict_ids(P(t, x), ids), E.restrict_ids(P(t, y, yrun), ids), n_boot=a.n_boot, seed=a.seed)
                crow.append({**base, "status": "ok", **c})
        log(f"  {t} done")
    df = E.add_holm(pd.DataFrame(crow))
    df["multiplicity_note"] = "Holm over all inferential A4 rows (descriptive); no interaction tests"
    save(df, "A4_subgroup_contrasts")
    save(pd.DataFrame(arow), "A4_subgroup_auroc")
    save(pd.DataFrame(calrow), "A4_subgroup_calibration")

# ------------------------------------------------------------------ A5
if "A5" in SECTIONS:
    log("A5 redundancy")
    arms = {x.name: x for x in resolve_arms(cfg)}
    rows = []
    for t in TASKS:
        tv = TaskView(ds, t, cfg["tasks"][t])
        z = np.load(V3 / "splits" / f"folds_{t}.npz")
        if not np.array_equal(z["seqn"], tv.seqn) or not np.array_equal(z["y"], tv.y):
            raise SystemExit(f"A5 stop: dataset rows for {t} differ from the saved split")
        X, cat, cols = tabular_part(arms["l2_tab__lr"], tv)
        for x in ["l3_act__lr", "l4_probe_L__lr"]:
            for sens, alphas in [("ridge_loo", np.logspace(-2, 4, 13)), ("near_ols", np.array([1e-6]))]:
                o = E.redundancy(P(t, x), X, cat, tv.seqn, z["folds"], alphas=alphas,
                                 n_boot=a.n_boot if sens == "ridge_loo" else 0, seed=a.seed)
                rows.append({"task": t, "actigraphy_arm": x, "tabular_design": "l2_tab__lr blocks", "variant": sens,
                             "n_tab_columns": len(cols), **o})
                log(f"  {t} {x} {sens}: R2={o['r2_oos_mean']:.3f} AUROC score={o['auroc_score']:.3f} "
                    f"resid={o['auroc_residual']:.3f}")
    save(pd.DataFrame(rows), "A5_redundancy")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


prov = {"script": "scripts/13_exploratory_a.py", "sections": sorted(SECTIONS), "n_boot": a.n_boot, "seed": a.seed,
        "final": FINAL, "plan_sha256": sha(ROOT / "docs/EXPLORATORY_PLAN_AB_2026-12-21.md"),
        "code_sha256": {p: sha(ROOT / p) for p in ["pat_mm/exploratory.py", "pat_mm/metrics.py", "pat_mm/report.py",
                                                   "scripts/13_exploratory_a.py"]},
        "inputs": [V3.name, GPU.name], "g1_max_abs_dp": float(g1.max_abs_dp_cal.max()),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": sys.argv}
atomic_write_text(OUT / f"provenance_{'_'.join(sorted(SECTIONS))}{TAG}.json", json.dumps(prov, indent=2))
log("done")
