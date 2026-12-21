"""Exploratory analyses A1-A6 (docs/EXPLORATORY_PLAN_AB_2026-12-21.md, frozen 2026-12-21). READ-ONLY on runs.

Every result here is EXPLORATORY (plan written after the main results were read). Nothing in this module fits a
model on outer-test scores except where the plan says so (A5 cross-fitted redundancy regression uses the saved outer
folds; A6 refits l3_tab_act__lr on the saved splits after a reproduction gate).

Cross-run pairing (A1, A4): allowed only after `check_cross_run_pairing` (gate G1) passes: identical split files,
identical (repeat, fold) participant sets and labels in both arms, and a shared reference arm reproducing to 1e-9.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_curve

from . import metrics as M
from . import report as R

LABEL_IMPROVE, LABEL_DECREASE = "evidence of improvement", "evidence of decrease"
LABEL_UNCERTAIN, LABEL_NONE = "uncertain", "no demonstrated improvement"
EPS = 1e-6


# ------------------------------------------------------------------ labels (rule frozen in the plan)
def label(lo: float, hi: float, cvt_p: float, n_repeats: int, cvt_mean: float | None = None) -> str:
    """Two-criterion label. CI excludes 0 (direction) AND cvt p < 0.05 in the same direction -> evidence; exactly
    one criterion -> uncertain; neither -> no demonstrated improvement. With 1 repeat the plan caps at 'uncertain'."""
    ci_up, ci_down = bool(np.isfinite(lo) and lo > 0), bool(np.isfinite(hi) and hi < 0)
    t_ok = bool(np.isfinite(cvt_p) and cvt_p < 0.05)
    if t_ok and cvt_mean is not None and (ci_up or ci_down) and np.sign(cvt_mean) != (1 if ci_up else -1):
        return LABEL_UNCERTAIN          # the two criteria disagree in direction
    if ci_up or ci_down:
        if t_ok and n_repeats >= 2:
            return LABEL_IMPROVE if ci_up else LABEL_DECREASE
        return LABEL_UNCERTAIN
    return LABEL_UNCERTAIN if t_ok else LABEL_NONE


# ------------------------------------------------------------------ loading + gate G1
def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_checked(run_dir: Path, task: str, arm: str, n_splits: int = 5) -> pd.DataFrame:
    """Validated predictions restricted to complete repeats (against the run's own split manifest)."""
    sm = R.load_split_manifest(run_dir)
    d = R._checked(run_dir, task, arm, n_splits, sm)
    if d.empty:
        raise ValueError(f"no predictions: {run_dir.name}/{task}/{arm}")
    reps = R.complete_repeats(d, n_splits, sm, task)
    if not reps:
        raise ValueError(f"no complete repeat: {run_dir.name}/{task}/{arm}")
    return d[d.repeat.isin(reps)].reset_index(drop=True)


def splits_identical(run_a: Path, run_b: Path) -> dict:
    fa = sorted(p.name for p in (run_a / "splits").iterdir() if p.is_file())
    fb = sorted(p.name for p in (run_b / "splits").iterdir() if p.is_file())
    if fa != fb:
        return {"ok": False, "reason": f"different split file sets {fa} vs {fb}"}
    bad = [f for f in fa if _sha(run_a / "splits" / f) != _sha(run_b / "splits" / f)]
    return {"ok": not bad, "files": fa, "differing": bad}


def paired_on_common(da: pd.DataFrame, db: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Restrict to common complete repeats; assert identical participants and labels in every (repeat, fold)."""
    reps = sorted(set(da.repeat) & set(db.repeat))
    if not reps:
        raise ValueError("no common complete repeat")
    da, db = da[da.repeat.isin(reps)], db[db.repeat.isin(reps)]
    ka = da.sort_values(["repeat", "fold", "seqn"])[["repeat", "fold", "seqn", "y"]].to_numpy()
    kb = db.sort_values(["repeat", "fold", "seqn"])[["repeat", "fold", "seqn", "y"]].to_numpy()
    if ka.shape != kb.shape or not np.array_equal(ka, kb):
        raise ValueError("arms differ in (repeat, fold, seqn, y): not pairable")
    return da.reset_index(drop=True), db.reset_index(drop=True), reps


def check_cross_run_pairing(run_a: Path, run_b: Path, tasks: list[str], ref_arm: str = "l2_tab__lr",
                            tol: float = 1e-9) -> pd.DataFrame:
    """Gate G1 per task. Raises if any check fails; returns the evidence table."""
    s = splits_identical(run_a, run_b)
    if not s["ok"]:
        raise ValueError(f"G1 failed: split files differ: {s}")
    rows = []
    for t in tasks:
        da, db = load_checked(run_a, t, ref_arm), load_checked(run_b, t, ref_arm)
        da, db, reps = paired_on_common(da, db)
        m = da.merge(db, on=["repeat", "fold", "seqn"], suffixes=("_a", "_b"))
        dp = float(np.max(np.abs(m.p_cal_a - m.p_cal_b)))
        dr = float(np.max(np.abs(m.p_raw_a - m.p_raw_b)))
        rows.append({"task": t, "ref_arm": ref_arm, "common_repeats": ",".join(map(str, reps)), "n_rows": len(m),
                     "max_abs_dp_cal": dp, "max_abs_dp_raw": dr, "split_files_identical": True, "ok": max(dp, dr) <= tol})
    out = pd.DataFrame(rows)
    if not out.ok.all():
        raise ValueError(f"G1 failed: reference arm does not reproduce:\n{out}")
    return out


# ------------------------------------------------------------------ A1 / A4 contrasts
def contrast(da: pd.DataFrame, db: pd.DataFrame, n_boot: int, seed: int = 0) -> dict:
    """Paired AUROC contrast (same estimand/inference as report.contrast_table) + frozen label."""
    da, db, reps = paired_on_common(da, db)
    c = M.compare_cv(da, db, estimand="mean-within-fold", n_boot=n_boot, seed=seed, probability="p_cal")
    fa, fb = M.fold_metrics(da), M.fold_metrics(db)
    fd = fa.merge(fb, on=["repeat", "fold"], suffixes=("_a", "_b"))
    n_test = float(fd.n_a.mean())
    n_total = float(da.seqn.nunique())
    t = M.corrected_repeated_cv_t((fd.auroc_a - fd.auroc_b).to_numpy(), n_total - n_test, n_test)
    lo, hi = c.get("d_auroc_lo", np.nan), c.get("d_auroc_hi", np.nan)
    return {"repeats": ",".join(map(str, reps)), "n_repeats": len(reps), "n": c["n_participants"], "events": c["events"],
            "auroc_a": c["auroc_a"], "auroc_b": c["auroc_b"], "d_auroc": c["d_auroc"], "d_auroc_lo": lo, "d_auroc_hi": hi,
            "p_centered_approx": c.get("d_auroc_p_centered_approx", np.nan), "n_valid_boot": c.get("n_valid_boot_auroc"),
            "d_brier": c.get("d_brier"), "d_brier_lo": c.get("d_brier_lo"), "d_brier_hi": c.get("d_brier_hi"),
            "cvt_mean_fold_diff": t["mean"], "cvt_lo": t["lo"], "cvt_hi": t["hi"], "cvt_p_approx": t["p_approx"],
            "cvt_status": t["status"], "label": label(lo, hi, t["p_approx"], len(reps), t["mean"])}


def add_holm(df: pd.DataFrame, col: str = "p_centered_approx", by: str | None = None) -> pd.DataFrame:
    df = df.copy()
    df["p_holm_family"] = np.nan
    groups = [df.index] if by is None else [g.index for _, g in df.groupby(by)]
    for idx in groups:
        ok = df.loc[idx, col].notna()
        if ok.any():
            df.loc[idx[ok.to_numpy()], "p_holm_family"] = M.holm(df.loc[idx[ok.to_numpy()], col].to_numpy())
    return df


# ------------------------------------------------------------------ A2 decision curves
def _per_repeat_arrays(d: pd.DataFrame, ids: np.ndarray) -> list[np.ndarray]:
    """For each repeat (sorted), p_cal aligned to `ids` (every participant exactly once per complete repeat)."""
    out = []
    for r in sorted(d.repeat.unique()):
        g = d[d.repeat == r].set_index("seqn").p_cal
        if g.index.duplicated().any() or len(g) != len(ids):
            raise ValueError(f"repeat {r}: not one prediction per participant")
        out.append(g.reindex(ids).to_numpy(float))
    return out


def net_benefit_w(y: np.ndarray, p: np.ndarray, t: float, W: np.ndarray) -> np.ndarray:
    """Net benefit of 'treat if p >= t' for each weight row of W (B, n): TP/N - FP/N * t/(1-t)."""
    treat = (p >= t).astype(float)
    N = W.sum(axis=1)
    tp = W @ (treat * y)
    fp = W @ (treat * (1 - y))
    return (tp - fp * t / (1 - t)) / N


def net_benefit(y, p, t) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(net_benefit_w(y, p, t, np.ones((1, len(y))))[0])


def decision_curves(arms: dict[str, pd.DataFrame], thresholds) -> pd.DataFrame:
    """Point net benefit (mean over repeats of the pooled-over-folds NB) + treat-all / treat-none."""
    rows = []
    for name, d in arms.items():
        ids = np.sort(d.seqn.unique())
        y = d.drop_duplicates("seqn").set_index("seqn").y.reindex(ids).to_numpy(float)
        P = _per_repeat_arrays(d, ids)
        for t in thresholds:
            rows.append({"arm": name, "threshold": t, "net_benefit": float(np.mean([net_benefit(y, p, t) for p in P])),
                         "n_repeats": len(P)})
    prev = float(y.mean())
    for t in thresholds:
        rows.append({"arm": "treat_all", "threshold": t, "net_benefit": prev - (1 - prev) * t / (1 - t), "n_repeats": 0})
        rows.append({"arm": "treat_none", "threshold": t, "net_benefit": 0.0, "n_repeats": 0})
    return pd.DataFrame(rows)


def delta_net_benefit(da: pd.DataFrame, db: pd.DataFrame, thresholds, n_boot: int, seed: int = 0,
                      chunk: int = 250) -> list[dict]:
    """NB(a) - NB(b) per threshold; label-stratified participant bootstrap (conditional on fixed scores)."""
    da, db, reps = paired_on_common(da, db)
    ids = np.sort(da.seqn.unique())
    y = da.drop_duplicates("seqn").set_index("seqn").y.reindex(ids).to_numpy(float)
    Pa, Pb = _per_repeat_arrays(da, ids), _per_repeat_arrays(db, ids)
    rng = np.random.default_rng(seed)
    one = np.ones((1, len(ids)))
    obs = {t: float(np.mean([net_benefit_w(y, a, t, one)[0] - net_benefit_w(y, b, t, one)[0] for a, b in zip(Pa, Pb)]))
           for t in thresholds}
    boot = {t: [] for t in thresholds}
    done = 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        W = M._strat_multiplicities(y.astype(int), bsz, rng).astype(float)
        for t in thresholds:
            boot[t].append(np.mean([net_benefit_w(y, a, t, W) - net_benefit_w(y, b, t, W) for a, b in zip(Pa, Pb)], axis=0))
        done += bsz
    out = []
    for t in thresholds:
        d = np.concatenate(boot[t])
        out.append({"threshold": t, "d_net_benefit": obs[t], "lo": float(np.percentile(d, 2.5)),
                    "hi": float(np.percentile(d, 97.5)), "p_centered_approx": M.centered_bootstrap_p(d, obs[t]),
                    "n_repeats": len(reps), "n": len(ids), "events": int(y.sum())})
    return out


# ------------------------------------------------------------------ A3 operating points
def operating_point(y, p, specificity: float) -> dict:
    """Highest-sensitivity ROC point with specificity >= target ('positive if p >= threshold')."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    ok = fpr <= 1 - specificity + 1e-12
    cand = np.flatnonzero(ok)
    best = cand[tpr[cand] == tpr[cand].max()]
    i = best[np.argmin(fpr[best])]          # same sensitivity -> highest specificity
    P, N = y.sum(), len(y) - y.sum()
    tp, fp = tpr[i] * P, fpr[i] * N
    fn, tn = P - tp, N - fp
    return {"threshold": float(thr[i]), "sensitivity": float(tpr[i]), "specificity": float(1 - fpr[i]),
            "ppv": float(tp / (tp + fp)) if tp + fp > 0 else float("nan"),
            "npv": float(tn / (tn + fn)) if tn + fn > 0 else float("nan")}


def operating_points(d: pd.DataFrame, specificities=(0.8, 0.9)) -> pd.DataFrame:
    """Mean-within-fold: per test fold, then mean over folds within repeat, then over repeats (+ fold SD)."""
    rows = []
    for s in specificities:
        per = []
        for (r, f), g in d.groupby(["repeat", "fold"]):
            per.append({"repeat": r, "fold": f, **operating_point(g.y, g.p_cal, s)})
        per = pd.DataFrame(per)
        rep = per.groupby("repeat")[["sensitivity", "specificity", "ppv", "npv"]].mean()
        row = {"target_specificity": s, "n_repeats": len(rep), "n_folds": len(per)}
        for k in ["sensitivity", "specificity", "ppv", "npv"]:
            row[k] = float(rep[k].mean())
            row[f"{k}_fold_sd"] = float(per[k].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ A4 subgroups
def restrict_ids(d: pd.DataFrame, ids) -> pd.DataFrame:
    return d[d.seqn.isin(set(int(x) for x in ids))].reset_index(drop=True)


def calibration_by_repeat(d: pd.DataFrame) -> dict:
    vals = [M.calibration_summary(g.y.to_numpy(), g.p_cal.to_numpy()) for _, g in d.groupby("repeat")]
    out = {}
    for k in ["calibration_intercept", "calibration_slope", "mean_prediction", "prevalence"]:
        out[k] = float(np.nanmean([v[k] for v in vals]))
    out["calibration_status"] = ";".join(sorted({v["calibration_status"] for v in vals}))
    return out


# ------------------------------------------------------------------ A5 redundancy
def redundancy(score: pd.DataFrame, X: np.ndarray, cat_idx: list[int], task_seqn: np.ndarray, folds: np.ndarray,
               alphas=np.logspace(-2, 4, 13), n_boot: int = 0, seed: int = 0) -> dict:
    """How much of an actigraphy out-of-fold score (logit p_cal) is linearly predictable from the tabular design.

    For each repeat: ridge regression (alpha by efficient LOO inside each training part) cross-fitted on that
    repeat's saved outer folds -> out-of-sample R^2; residual = score - prediction. Reports AUROC of the score, of its
    tabular prediction and of the residual (mean-within-fold estimand). The residual AUROC CI is conditional on fixed
    residuals.

    Caveat (found by unit test): AUROC is scale-free, so any shrinkage leaves residual = e + delta * (tabular part);
    when e is small the residual AUROC partly reflects the shrunk tabular signal. Report it next to R^2 and next to
    the near-OLS sensitivity (alphas=[1e-6])."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = [i for i in range(X.shape[1]) if i not in set(cat_idx)]
    tr_ = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
    if cat_idx:
        tr_.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
                    sorted(cat_idx)))
    pos = {int(s): i for i, s in enumerate(task_seqn)}
    r2s, frames = [], []
    for r in sorted(score.repeat.unique()):
        g = score[score.repeat == r]
        rows = np.array([pos[int(s)] for s in g.seqn])
        s = logit(np.clip(g.p_cal.to_numpy(float), EPS, 1 - EPS))
        if not np.array_equal(folds[r][rows], g.fold.to_numpy()):
            raise ValueError(f"repeat {r}: score folds differ from the saved split")
        pred = np.full(len(rows), np.nan)
        for f in np.unique(g.fold):
            te, trm = g.fold.to_numpy() == f, g.fold.to_numpy() != f
            m = Pipeline([("pre", ColumnTransformer(tr_, remainder="drop")), ("reg", RidgeCV(alphas=alphas))])
            m.fit(X[rows[trm]], s[trm])
            pred[te] = m.predict(X[rows[te]])
        r2s.append(1 - np.sum((s - pred) ** 2) / np.sum((s - s.mean()) ** 2))
        frames.append(pd.DataFrame({"seqn": g.seqn.to_numpy(), "y": g.y.to_numpy(), "repeat": r, "fold": g.fold.to_numpy(),
                                    "score": s, "tab_pred": pred, "resid": s - pred}))
    F = pd.concat(frames, ignore_index=True)

    def mwf(col):
        return M.aggregate_cv(F.assign(p_cal=F[col]), n_boot=0)["auroc"]

    out = {"r2_oos_mean": float(np.mean(r2s)), "r2_oos_min": float(np.min(r2s)), "r2_oos_max": float(np.max(r2s)),
           "n_repeats": len(r2s), "auroc_score": mwf("score"), "auroc_tab_pred_of_score": mwf("tab_pred"),
           "auroc_residual": mwf("resid")}
    if n_boot:
        a = M.aggregate_cv(F.assign(p_cal=F["resid"]), n_boot=n_boot, seed=seed)
        out["auroc_residual_lo"], out["auroc_residual_hi"] = a["auroc_lo"], a["auroc_hi"]
    return out


# ------------------------------------------------------------------ A6 feature groups (fixed before computing)
def act_feature_groups(cols: list[str]) -> dict[str, list[str]]:
    """Mapping of the 46 primary hand-crafted predictors onto the plan's five groups."""
    g = {"volume": [], "hourly_profile": [], "rhythm": [], "sleep_window": [], "wear": []}
    for c in cols:
        if c in ("mean_log1p_mims", "sd_log1p_mims"):
            g["volume"].append(c)
        elif c.startswith("hr") or c in ("evening_share_mims", "morning_share_mims"):
            g["hourly_profile"].append(c)
        elif c.startswith(("M10", "L5", "RA", "IS_", "IV_")):
            g["rhythm"].append(c)
        elif c.startswith("sleep_"):
            g["sleep_window"].append(c)
        elif c == "frac_nonwear":
            g["wear"].append(c)
        else:
            raise ValueError(f"unmapped actigraphy feature {c}")
    return g
