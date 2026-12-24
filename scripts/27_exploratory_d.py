"""Exploratory plan D runner (docs/EXPLORATORY_PLAN_D_BASELINE_LADDER_2026-12-23.md). Runs on Colab CPU.

  --phase check   data only: designs, splits and every cached embedding key. Fits nothing.
  --phase fit     one atomic checkpoint per (task, repeat, fold); reruns skip finished ones. Gate G2 inside.
  --phase eval    10,000-replicate tables. Refuses to run on incomplete folds.
Tasks are independent: several `--phase fit --tasks <t>` processes may run at the same time.
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pat_mm import exploratory as E
from pat_mm import exploratory_c as C
from pat_mm import exploratory_d as D
from pat_mm import metrics as M
from pat_mm.arms import Context
from pat_mm.config import load_config
from pat_mm.cv import split
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.provenance import atomic_write_text

ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["check", "fit", "eval"], required=True)
ap.add_argument("--tasks", nargs="*", default=D.TASKS)
ap.add_argument("--cache-s", default=str(OUTPUTS / "scientific_main_v3/cache/emb"))
ap.add_argument("--cache-l", default=str(OUTPUTS / "scientific_gpu_v1_b/cache/emb"))
ap.add_argument("--out", default=str(OUTPUTS / "exploratory_d_v1"))
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()
OUT, RUNS = Path(a.out), {"v3": OUTPUTS / "scientific_main_v3", "gpu": OUTPUTS / "scientific_gpu_v1_merged"}
PLAN = ROOT / "docs/EXPLORATORY_PLAN_D_BASELINE_LADDER_2026-12-23.md"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
ck = lambda t, r, f: OUT / "folds" / f"{t}_r{r}_f{f}.pkl"
(OUT / "folds").mkdir(parents=True, exist_ok=True)

if a.phase == "eval":
    missing = [ck(t, r, f).name for t in a.tasks for r in range(5) for f in range(5) if not ck(t, r, f).exists()]
    if missing:
        raise SystemExit(f"stop: {len(missing)} fold checkpoints missing, e.g. {missing[:3]}")
    tag = "" if a.n_boot >= 10000 else f"__PROVISIONAL_boot{a.n_boot}"
    tabs, gates = {"auroc": [], "increments": [], "ladder_change": []}, []
    for t in a.tasks:
        parts = [pickle.load(open(ck(t, r, f), "rb")) for r in range(5) for f in range(5)]
        gates.append(pd.concat([p["g2"] for p in parts]))
        for k, df in zip(tabs, D.evaluate(pd.concat([p["preds"] for p in parts], ignore_index=True), a.n_boot)):
            tabs[k].append(df.assign(task=t))
        log(f"{t} evaluated")
    g2 = pd.concat(gates)
    if not g2.ok.all() or len(g2) != 25 * len(D.STORED) * len(a.tasks):
        raise SystemExit("stop: G2 incomplete or failed")
    for k, v in tabs.items():
        atomic_write_text(OUT / f"D_{k}{tag}.csv", pd.concat(v).to_csv(index=False))
    atomic_write_text(OUT / f"G2_refit_reproduction{tag}.csv", g2.to_csv(index=False))
    atomic_write_text(OUT / f"provenance{tag}.json", json.dumps({
        "plan_sha256": sha(PLAN), "n_boot": a.n_boot, "tasks": a.tasks, "platform": platform.platform(),
        "code_sha256": {p: sha(ROOT / p) for p in ("pat_mm/exploratory_d.py", "scripts/27_exploratory_d.py", "pat_mm/exploratory_c.py",
                                                   "pat_mm/models/tabular.py", "pat_mm/metrics.py", "pat_mm/arms.py")},
        "g2_max_dp_cal": float(g2.max_abs_dp_cal.max()), "g2_max_d_auroc": float(g2.abs_d_auroc.max()),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
    log("eval done")
    raise SystemExit(0)

cfg, cfg_gpu = (load_config(RUNS[k] / "config_snapshot.yaml") for k in ("v3", "gpu"))
for k in ("tabular", "calibration", "cv", "cohort"):
    if cfg.get(k) != cfg_gpu.get(k):
        raise SystemExit(f"stop: v3 and gpu configs differ in '{k}'")
if cfg["run"]["seed"] != C.SEED0:
    raise SystemExit("stop: seed differs from the stored runs")
C.forbid_encoding()
ds = build_dataset(cfg, log=lambda *x: None)
ctx = {"PAT_S": Context(ds, cfg, embed_cache_dir=a.cache_s, log=lambda *x: None),
       "PAT_L": Context(ds, cfg, embed_cache_dir=a.cache_l, log=lambda *x: None), "HAND": None}

for t in a.tasks:
    tv = TaskView(ds, t, cfg["tasks"][t])
    z = np.load(RUNS["v3"] / "splits" / f"folds_{t}.npz")
    if not (np.array_equal(z["seqn"], tv.seqn) and np.array_equal(z["y"], tv.y)):
        raise SystemExit(f"stop: {t}: dataset rows differ from the saved split")
    if sha(RUNS["v3"] / "splits" / f"folds_{t}.npz") != sha(RUNS["gpu"] / "splits" / f"folds_{t}.npz"):
        raise SystemExit(f"stop: {t}: v3 and gpu split files differ")
    y = tv.y.astype(int)
    steps = D.step_columns(ds.blocks, tv.columns(cfg["block_sets"]["l2_blocks"]))
    design = {s: (tv.tab_matrix(c), [i for i, x in enumerate(c) if ds.kinds.get(x) == "categorical"]) for s, c in steps.items()}
    stored = {k: E.load_checked(RUNS[run], t, arm) for k, (run, arm) in D.STORED.items()}
    for r in range(5):
        for f in range(int(cfg["cv"]["n_splits"])):
            if a.phase == "fit" and ck(t, r, f).exists():
                continue
            t0 = time.time()
            tr, te = split(z["folds"], r, f)
            js = C.job_seed(r, f)
            isp = C.inner_splits_for(y[tr], js, cfg)
            prov = {rep: C.Provider(rep, tv, ctx[rep], tr, te, r, f, isp) for rep in D.ACTS[1:]}
            if a.phase == "check":
                for rep in ("PAT_S", "PAT_L"):          # raises (encoding forbidden) if any scope is not in the cache
                    prov[rep].outer(); [prov[rep].inner(i) for i in range(len(isp))]
                continue
            preds, g2 = [], []
            for s, (X, cat) in design.items():
                for act in D.ACTS:
                    p, info = D.fit_cell(X, cat, act, prov.get(act), y, tr, te, cfg, js)
                    preds.append(pd.DataFrame({"step": s, "act": act, "repeat": r, "fold": f, "seqn": tv.seqn[te], "y": y[te],
                                               "p_cal": p, "selected_C": info["selected_C"]}))
                    if (s, act) in stored:
                        q = stored[s, act]
                        q = q[(q.repeat == r) & (q.fold == f)].set_index("seqn").reindex(tv.seqn[te]).p_cal.to_numpy()
                        dp, da = float(np.max(np.abs(q - p))), abs(M.auroc(y[te], p) - M.auroc(y[te], q))
                        ok = bool(np.isfinite(dp) and dp <= C.G2_TOL and da <= C.G2_TOL_AUC)
                        g2.append({"task": t, "step": s, "act": act, "arm": D.STORED[s, act][1], "repeat": r, "fold": f,
                                   "max_abs_dp_cal": dp, "abs_d_auroc": da, "ok": ok})
                        if not ok:
                            pd.DataFrame(g2).to_csv(OUT / f"G2_FAILED_{t}_r{r}_f{f}.csv", index=False)
                            raise SystemExit(f"G2 failed: {t} step {s} {act} r{r} f{f}: dp={dp:.2e} dAUROC={da:.2e}")
            tmp = ck(t, r, f).with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"preds": pd.concat(preds, ignore_index=True), "g2": pd.DataFrame(g2)}, fh)
            os.replace(tmp, ck(t, r, f))
            log(f"{t} r{r} f{f} done in {time.time() - t0:.0f}s; G2 max dp {max(x['max_abs_dp_cal'] for x in g2):.1e}")
    if any(c.stats["embed_computed"] for c in ctx.values() if c is not None):
        raise SystemExit("G1 failed: embeddings were computed")
    log(f"{t}: {a.phase} ok; steps {[len(c) for c in steps.values()]}")
