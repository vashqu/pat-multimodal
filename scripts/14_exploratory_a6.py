"""Exploratory plan A6: attribution of the hand-crafted actigraphy gain (l3_tab_act__lr), tasks ssri,
sleep_abnormal, depression. Writes only to outputs/exploratory_a_v1/. EXPLORATORY.

Gate G2 first: refitting l3_tab_act__lr on the saved splits with the run's seed rule must reproduce the stored
p_cal (and the reconstructed final pipeline must reproduce p_raw) within 1e-9 on every fold, else stop.
Then per test fold: grouped permutation importance (20 permutations, the group's columns permuted jointly with one
row permutation) as the drop in fold AUROC; aggregated with the mean-within-fold weights (P*N per fold), averaged over
repeats. Standardized LR coefficients of the actigraphy columns, mean/SD over the 25 outer fits.
Caveat: permutation breaks correlations with the tabular predictors (importance = unique contribution only).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pat_mm import exploratory as E
from pat_mm.arms import Context, build_matrix, fit_predict, resolve_arms
from pat_mm.config import load_config
from pat_mm.cv import split
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.models.tabular import make_lr_pipeline
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.provenance import atomic_write_text

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="ssri,sleep_abnormal,depression")
ap.add_argument("--n-perm", type=int, default=20)
ap.add_argument("--repeats", type=int, default=5)
a = ap.parse_args()
FINAL = a.n_perm >= 20 and a.repeats == 5
TAG = "" if FINAL else f"__PROVISIONAL_perm{a.n_perm}_rep{a.repeats}"

V3, OUT = OUTPUTS / "scientific_main_v3", OUTPUTS / "exploratory_a_v1"
ARM = "l3_tab_act__lr"
cfg = load_config(V3 / "config_snapshot.yaml")
ds = build_dataset(cfg, log=lambda *x: None)
ctx = Context(ds, cfg, log=lambda *x: None)
arm = {x.name: x for x in resolve_arms(cfg)}[ARM]
seed0 = cfg["run"]["seed"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


g2, imp, coef = [], [], []
for t in a.tasks.split(","):
    tv = TaskView(ds, t, cfg["tasks"][t])
    z = np.load(V3 / "splits" / f"folds_{t}.npz")
    if not (np.array_equal(z["seqn"], tv.seqn) and np.array_equal(z["y"], tv.y)):
        raise SystemExit(f"stop: dataset rows for {t} differ from the saved split")
    stored = E.load_checked(V3, t, ARM)
    X, cat = build_matrix(arm, tv, ctx)
    tab_cols = tv.columns(arm.blocks)
    act_cols = tv.act_feature_columns(arm.options.get("act_feature_set", "primary"))
    if X.shape[1] != len(tab_cols) + len(act_cols):
        raise SystemExit("stop: column bookkeeping mismatch")
    groups = E.act_feature_groups(act_cols)
    gidx = {g: [len(tab_cols) + act_cols.index(c) for c in cs] for g, cs in groups.items()}
    rng = np.random.default_rng(12345)
    for r in range(a.repeats):
        for f in range(cfg["cv"]["n_splits"]):
            tr, te = split(z["folds"], r, f)
            js = seed0 + 97 * r + f
            np.random.seed(js)
            p, info = fit_predict(arm, tv, ctx, tr, te, seed=js, repeat=r, fold=f)
            s = stored[(stored.repeat == r) & (stored.fold == f)].set_index("seqn").reindex(tv.seqn[te])
            dp = float(np.max(np.abs(s.p_cal.to_numpy() - p)))
            m = make_lr_pipeline(cfg, cat, X.shape[1], js, C=info["selected_C"], options=arm.options).fit(X[tr], tv.y[tr])
            praw = m.predict_proba(X[te])[:, 1]
            dr = float(np.max(np.abs(praw - info["p_raw"])))
            g2.append({"task": t, "repeat": r, "fold": f, "max_abs_dp_cal_vs_stored": dp, "max_abs_dp_raw_rebuilt": dr,
                       "calibrator_b": info["calibrator"]["b"], "ok": dp <= 1e-9 and dr <= 1e-9})
            if not g2[-1]["ok"]:
                pd.DataFrame(g2).to_csv(OUT / "audit" / f"g2_refit_reproduction_FAILED{TAG}.csv", index=False)
                raise SystemExit(f"G2 failed on {t} r{r} f{f}: dp_cal={dp:.2e} dp_raw={dr:.2e}")
            yte = tv.y[te]
            P, N = yte.sum(), len(yte) - yte.sum()
            base = roc_auc_score(yte, praw)          # calibrator is monotone (b > 0 checked below): same AUROC
            if info["calibrator"]["b"] <= 0:
                raise SystemExit("stop: non-monotone calibrator; AUROC on p_raw would differ from p_cal")
            for g, idx in gidx.items():
                drops = []
                for _ in range(a.n_perm):
                    Xp = X[te].copy()
                    perm = rng.permutation(len(te))
                    Xp[:, idx] = Xp[perm][:, idx]
                    drops.append(base - roc_auc_score(yte, m.predict_proba(Xp)[:, 1]))
                imp.append({"task": t, "repeat": r, "fold": f, "group": g, "n_features": len(idx), "w": P * N,
                            "drop_mean": float(np.mean(drops)), "drop_sd_perm": float(np.std(drops, ddof=1))})
            lr = m.named_steps["clf"]
            names = m.named_steps["pre"].get_feature_names_out()
            for j, nm in enumerate(names):
                if not nm.startswith("num__x"):
                    continue
                col = int(nm[len("num__x"):])
                if col >= len(tab_cols):
                    coef.append({"task": t, "repeat": r, "fold": f, "feature": act_cols[col - len(tab_cols)],
                                 "std_coef": float(lr.coef_[0, j])})
        log(f"{t} repeat {r} done (G2 ok so far: {sum(x['ok'] for x in g2)}/{len(g2)})")

g2 = pd.DataFrame(g2)
atomic_write_text(OUT / "audit" / f"g2_refit_reproduction{TAG}.csv", g2.to_csv(index=False))
I = pd.DataFrame(imp)
per_rep = I.groupby(["task", "group", "repeat"]).apply(lambda d: np.average(d.drop_mean, weights=d.w)).rename("drop").reset_index()
summ = per_rep.groupby(["task", "group"]).agg(auroc_drop_mwf=("drop", "mean"), sd_over_repeats=("drop", "std")).reset_index()
summ = summ.merge(I.groupby(["task", "group"]).agg(n_features=("n_features", "first"),
                                                   fold_sd=("drop_mean", "std")).reset_index(), on=["task", "group"])
summ["note"] = "permutation of the group's columns on the test fold; unique (not shared) contribution; descriptive"
atomic_write_text(OUT / f"A6_group_permutation_importance{TAG}.csv", summ.to_csv(index=False))
atomic_write_text(OUT / f"A6_group_permutation_folds{TAG}.csv", I.to_csv(index=False))
C = pd.DataFrame(coef)
cs = C.groupby(["task", "feature"]).std_coef.agg(["mean", "std", "count"]).reset_index()
cs["group"] = cs.feature.map({c: g for g, v in E.act_feature_groups(sorted(set(C.feature))).items() for c in v})
atomic_write_text(OUT / f"A6_standardized_coefficients{TAG}.csv", cs.to_csv(index=False))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


atomic_write_text(OUT / f"provenance_A6{TAG}.json", json.dumps({
    "script": "scripts/14_exploratory_a6.py", "arm": ARM, "tasks": a.tasks, "n_perm": a.n_perm, "repeats": a.repeats,
    "g2_all_ok": bool(g2.ok.all()), "g2_max_dp_cal": float(g2.max_abs_dp_cal_vs_stored.max()),
    "g2_max_dp_raw": float(g2.max_abs_dp_raw_rebuilt.max()),
    "plan_sha256": sha(ROOT / "docs/EXPLORATORY_PLAN_AB_2026-12-21.md"),
    "code_sha256": {p: sha(ROOT / p) for p in ["pat_mm/exploratory.py", "scripts/14_exploratory_a6.py"]},
    "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
log(f"done; G2 max dp_cal {g2.max_abs_dp_cal_vs_stored.max():.2e}, dp_raw {g2.max_abs_dp_raw_rebuilt.max():.2e}")
