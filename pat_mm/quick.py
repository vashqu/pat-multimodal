"""Interactive helpers for notebooks: run a few arms on one task right now (no files written).

Uses exactly the runner's machinery: explicit fit scopes (no global preprocessing), nested tuning, training-only
calibration and leakage guards. Reported AUROC is the mean-within-fold estimand (pair-weighted per repeat, averaged
over repeats); the pooled/bagged numbers are separate estimands and are not shown here.
"""
from __future__ import annotations

import time

import pandas as pd

from .arms import Context, fit_predict, resolve_arms
from .cv import make_folds, split
from .data.dataset import Dataset, TaskView
from .metrics import aggregate_cv
from .utils.seed import set_seed


def quick_cv(ds: Dataset, cfg: dict, task: str, arm_names: list[str], n_repeats: int = 1, folds: list[int] | None = None,
             ctx: Context | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Returns (metrics per arm, fold-level predictions, info per fit). `folds=[0]` evaluates one fold per repeat."""
    tv = TaskView(ds, task, cfg["tasks"][task])
    arms = {a.name: a for a in resolve_arms(cfg, include_disabled=True)}
    ctx = ctx or Context(ds, cfg)
    cv = cfg["cv"]
    fo = make_folds(tv.y, cv["n_splits"], n_repeats, cfg["run"]["seed"], cv["stratify"])
    rows, preds, infos = [], [], []
    for name in arm_names:
        arm = arms[name]
        bad = tv.violations(arm.blocks, arm.overlap)
        if bad:
            log(f"skip {name}: {'; '.join(bad)}")
            continue
        t0 = time.perf_counter()
        for r in range(n_repeats):
            for f in (folds if folds is not None else range(cv["n_splits"])):
                tr, te = split(fo, r, f)
                js = cfg["run"]["seed"] + 97 * r + f
                set_seed(js)
                p, info = fit_predict(arm, tv, ctx, tr, te, seed=js, repeat=r, fold=f)
                preds.append(pd.DataFrame({"arm": name, "repeat": r, "fold": f, "seqn": tv.seqn[te], "y": tv.y[te],
                                           "p_cal": p, "p_raw": info.get("p_raw", p)}))
                infos.append({"arm": name, "repeat": r, "fold": f, **{k: v for k, v in info.items() if k not in ("p_raw",)}})
        d = pd.concat([x for x in preds if x.arm.iloc[0] == name])
        agg = aggregate_cv(d)
        rows.append({"arm": name, "estimand": "mean-within-fold", "n": agg["n_participants"], "events": agg["events"],
                     "auroc": agg["auroc"], "brier": agg.get("brier"), "seconds": round(time.perf_counter() - t0, 1)})
        log(f"{name}: AUROC {rows[-1]['auroc']:.3f} ({rows[-1]['seconds']}s)")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), infos
