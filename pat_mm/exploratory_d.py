"""Exploratory plan D: activity increment over a ladder of nested covariate baselines
(docs/EXPLORATORY_PLAN_D_BASELINE_LADDER_2026-12-23.md). EXPLORATORY, post hoc. Reuses the original outcome pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import exploratory as E
from . import exploratory_c as C
from . import metrics as M
from .models.tabular import fit_predict_tabular

TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
ACTS = ["none", "HAND", "PAT_S", "PAT_L"]
# Variables or whole blocks ("@block") added at each step.
STEP_ADDS = {
    1: ["@demo"],
    2: ["@ses"],
    3: ["smoking_status", "@substance", "@medical"],
    4: ["@anthro", "@bp"],
    5: ["@labs_core"],
    6: ["@labs_fasting", "cotinine_ng_ml", "@metals", "@dxa", "@grip", "@oral", "@smell_taste", "@cognition"],
}
STEP_SIZES = {1: 2, 2: 7, 3: 17, 4: 22, 5: 35, 6: 57}
STORED = {(1, "none"): ("v3", "l0_demo__lr"), (1, "HAND"): ("v3", "l3_demo_act__lr"), (1, "PAT_S"): ("v3", "l4_probe_demo_S__lr"),
          (2, "none"): ("v3", "l1_ses__lr"), (6, "none"): ("v3", "l2_tab__lr"), (6, "HAND"): ("v3", "l3_tab_act__lr"),
          (6, "PAT_S"): ("v3", "l4_probe_tab_S__lr"), (6, "PAT_L"): ("gpu", "l4_probe_tab_L__lr")}
CONTRASTS = [("HAND", "none"), ("PAT_S", "none"), ("PAT_L", "none"), ("PAT_L", "HAND")]


def step_columns(blocks: dict[str, list[str]], l2_cols: list[str]) -> dict[int, list[str]]:
    """Cumulative column lists, each in the original L2 order (so steps 1, 2 and 6 equal the stored designs)."""
    seen: set[str] = set()
    out = {}
    for s, adds in STEP_ADDS.items():
        new = [c for a in adds for c in (blocks[a[1:]] if a.startswith("@") else [a])]
        if set(new) & seen or not set(new) <= set(l2_cols):
            raise ValueError(f"step {s}: repeated or unknown variables")
        seen |= set(new)
        out[s] = [c for c in l2_cols if c in seen]
        if len(out[s]) != STEP_SIZES[s]:
            raise ValueError(f"step {s}: {len(out[s])} variables, plan says {STEP_SIZES[s]}")
    if out[max(out)] != list(l2_cols):
        raise ValueError("the last step is not the full L2 set")
    return out


def fit_cell(X_tab: np.ndarray, cat: list[int], act: str, prov, y: np.ndarray, tr, te, cfg: dict, seed: int):
    """One nested fit: covariates [+ activity features], built per fit scope exactly as `arms.fit_predict` does."""
    info: dict = {}
    np.random.seed(seed)
    if act == "none":
        p = fit_predict_tabular("lr", X_tab[tr], y[tr], X_tab[te], cfg, cat, seed, info=info)
        return p, info
    Atr, Ate = prov.outer()
    inner = None
    if act != "HAND":
        def inner(itr, iva):
            Aa, Ab = prov.inner_by_split(itr, iva)
            return np.concatenate([X_tab[tr[itr]], Aa], axis=1), np.concatenate([X_tab[tr[iva]], Ab], axis=1)
    p = fit_predict_tabular("lr", np.concatenate([X_tab[tr], Atr], axis=1), y[tr], np.concatenate([X_tab[te], Ate], axis=1),
                            cfg, cat, seed, info=info, inner_features=inner)
    return p, info


def _cvt(fold_diff: pd.Series, d: pd.DataFrame) -> dict:
    n_test = float(M.fold_metrics(d).n.mean())
    return M.corrected_repeated_cv_t(fold_diff.to_numpy(), float(d.seqn.nunique()) - n_test, n_test)


def evaluate(preds: pd.DataFrame, n_boot: int, seed: int = 41) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`preds`: one task; columns step, act, repeat, fold, seqn, y, p_cal. All arms share one bootstrap draw.
    Returns (AUROC per cell, increments with labels, changes along the ladder)."""
    frames = {(s, a): g.drop(columns=["step", "act"]).assign(p_raw=np.nan) for (s, a), g in preds.groupby(["step", "act"])}
    obs, bt = C.joint_auroc_boot(frames, n_boot, seed)
    folds = {k: C.fold_aurocs(d) for k, d in frames.items()}
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    steps = sorted({s for s, _ in frames})
    auc = pd.DataFrame([{"step": s, "act": a, "auroc": obs[s, a], "lo": ci(bt[s, a])[0], "hi": ci(bt[s, a])[1]} for s, a in frames])
    rows = []
    for s in steps:
        for a, b in CONTRASTS:
            d, o = bt[s, a] - bt[s, b], obs[s, a] - obs[s, b]
            fd = folds[s, a] - folds[s, b]
            t, (lo, hi) = _cvt(fd, frames[s, a]), ci(d)
            n_rep = frames[s, a].repeat.nunique()
            rows.append({"step": s, "a": a, "b": b, "auroc_a": obs[s, a], "auroc_b": obs[s, b], "d_auroc": o, "lo": lo, "hi": hi,
                         "p_centered_approx": M.centered_bootstrap_p(d, o), "cvt_p_approx": t["p_approx"],
                         "label": E.label(lo, hi, t["p_approx"], n_rep, t["mean"])})
    inc = E.add_holm(pd.DataFrame(rows))
    ch = []
    for a in ACTS[1:]:
        for late in (5, 6):
            if late not in steps:
                continue
            f = lambda v: (v[1, a] - v[1, "none"]) - (v[late, a] - v[late, "none"])
            lo, hi = ci(f(bt))
            ch.append({"act": a, "change": f"increment at step 1 minus step {late}", "value": f(obs), "lo": lo, "hi": hi})
    return auc, inc, pd.DataFrame(ch)
