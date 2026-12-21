"""Reporting from finished (validated) predictions (WP4). Nothing here fits a model on outer-test scores.

Estimands (labelled in every output):
  mean-within-fold  primary AUROC: per repeat, pair-count-weighted mean of fold AUROCs (= sum of fold Mann-Whitney
                    numerators / sum of fold pair counts), then the arithmetic mean over the requested complete repeats;
                    Brier/log loss = participant mean loss over repeats, averaged over participants.
  equal-fold        sensitivity: equal-weight mean of fold AUROCs.
  pooled            secondary: AUROC of pooled calibrated cross-fitted scores per repeat (different models scored jointly).
  bagged            separate estimand: average each participant's probabilities over the complete repeats, then compute
                    AUROC, AUPRC, Brier, log loss, calibration AND paired differences / bootstrap intervals from those
                    averaged predictions (participants resampled jointly across arms). Repeat-wise model-procedure
                    quantities are reported in separately labelled `repeatwise_*` columns.
Repeat sets: `common` = repeats complete for every compared arm (usually repeat 0 when heavy arms exist);
`all-light` = repeats 0-4 for light arms only (heavy arms excluded, never compared against 5-repeat bagging).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .provenance import atomic_write_parquet, atomic_write_text, ids_digest, read_json

LEGACY_NOTE = "legacy schema (seqn, y, p): p used for both p_raw and p_cal"


def list_arms(run_dir: Path, task: str) -> list[str]:
    d = Path(run_dir) / "preds" / task
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def list_tasks(run_dir: Path) -> list[str]:
    d = Path(run_dir) / "preds"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def load_preds(run_dir: Path, task: str, arm: str, require_sidecar: bool = False) -> pd.DataFrame:
    """All fold-level test predictions with columns seqn, y, p (= p_cal), p_raw, p_cal, repeat, fold."""
    frames = []
    for f in sorted((Path(run_dir) / "preds" / task / arm).glob("r*_f*.parquet")):
        if require_sidecar and not f.with_suffix(".done.json").exists():
            continue
        r, fo = f.stem.split("_")
        d = pd.read_parquet(f)
        if "p_cal" not in d:
            d["p_raw"] = d["p"]; d["p_cal"] = d["p"]
        d["p"] = d["p_cal"]
        d["repeat"], d["fold"] = int(r[1:]), int(fo[1:])
        frames.append(d[["seqn", "y", "p", "p_raw", "p_cal", "repeat", "fold"]])
    cols = ["seqn", "y", "p", "p_raw", "p_cal", "repeat", "fold"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def load_split_manifest(run_dir: Path) -> dict | None:
    p = Path(run_dir) / "splits" / "split_manifest.json"
    return read_json(p) if p.exists() else None


def validate_predictions(df: pd.DataFrame, split_manifest: dict | None = None, task: str | None = None) -> None:
    """Raise ValueError on duplicate participants within a repeat, inconsistent labels, invalid probabilities, or
    (with a split manifest) fold test ids differing from the saved splits."""
    if df.empty:
        return
    if df.duplicated(["repeat", "seqn"]).any():
        bad = df[df.duplicated(["repeat", "seqn"], keep=False)].head(4)
        raise ValueError(f"duplicate participant predictions within a repeat: {bad[['repeat', 'fold', 'seqn']].values.tolist()}")
    if df.groupby("seqn").y.nunique().max() > 1:
        raise ValueError("inconsistent labels for the same participant across repeats/folds")
    for c in ("p_raw", "p_cal"):
        v = df[c].to_numpy(float)
        if not (np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()):
            raise ValueError(f"{c} not finite probabilities in [0, 1]")
    if split_manifest is not None and task is not None and task in split_manifest:
        sm = split_manifest[task]["folds"]
        for (r, f), g in df.groupby(["repeat", "fold"]):
            want = [x for x in sm[r] if x["fold"] == f] if r < len(sm) else []
            if not want or want[0]["test_ids_digest"] != ids_digest(np.sort(g.seqn.to_numpy())) and \
                    want[0]["test_ids_digest"] != ids_digest(g.seqn.to_numpy()):
                raise ValueError(f"repeat {r} fold {f}: test ids differ from the saved split manifest")


def complete_repeats(df: pd.DataFrame, n_splits: int, split_manifest: dict | None = None, task: str | None = None) -> list[int]:
    """Repeats with every fold present AND (if a manifest is given) exact expected participant coverage."""
    if df.empty:
        return []
    out = []
    for r, g in df.groupby("repeat"):
        if g.fold.nunique() != n_splits:
            continue
        if split_manifest is not None and task in split_manifest:
            if len(g) != split_manifest[task]["n"]:
                continue
        out.append(int(r))
    return sorted(out)


def _checked(run_dir, task, arm, n_splits, sm=None):
    d = load_preds(run_dir, task, arm)
    validate_predictions(d, sm, task)
    return d


def bag_predictions(d: pd.DataFrame, probability: str = "p_cal") -> pd.DataFrame:
    """BAGGED predictor: each participant's mean `probability` over the repeats present in `d` (which must be complete
    repeats: exactly one prediction per participant per repeat)."""
    if d.empty:
        return pd.DataFrame(columns=["seqn", "y", "p"])
    n_rep = d.repeat.nunique()
    g = d.groupby("seqn").agg(y=("y", "first"), p=(probability, "mean"), k=(probability, "size")).reset_index()
    if (g.k != n_rep).any():
        raise ValueError("bagged estimand requires exactly one prediction per participant in every repeat")
    return g.drop(columns="k")


def oof(run_dir: Path, task: str, arm: str, repeats: list[int] | None = None, n_splits: int = 5,
        probability: str = "p_cal") -> pd.DataFrame:
    """BAGGED estimand input: each participant's mean probability over the requested complete repeats."""
    d = _checked(run_dir, task, arm, n_splits)
    reps = complete_repeats(d, n_splits)
    if repeats is not None:
        reps = [r for r in reps if r in repeats]
    return bag_predictions(d[d.repeat.isin(reps)], probability)


def make_ensembles(run_dir: Path, cfg: dict) -> list[str]:
    """Fixed equal-weight averaging of CALIBRATED probabilities (sensitivity only; not L6 stacking).

    Per participant and fold: p = mean of member p_cal. No test-fold normalization: each participant's output depends
    only on its own member predictions, and identical calibrated members are preserved exactly."""
    made = []
    for ens in cfg.get("ensembles", []):
        for task in list_tasks(run_dir):
            mem = [load_preds(run_dir, task, m) for m in ens["members"]]
            if any(m.empty for m in mem):
                continue
            keys = set.intersection(*[set(zip(m.repeat, m.fold)) for m in mem])
            for r, f in sorted(keys):
                parts = [m[(m.repeat == r) & (m.fold == f)].sort_values("seqn").reset_index(drop=True) for m in mem]
                if not all(np.array_equal(parts[0].seqn.values, q.seqn.values) and np.array_equal(parts[0].y.values, q.y.values)
                           for q in parts[1:]):
                    raise ValueError(f"ensemble {ens['name']}: members not paired on repeat {r} fold {f}")
                p = np.mean([q.p_cal.to_numpy(float) for q in parts], axis=0)
                out = Path(run_dir) / "preds" / task / ens["name"] / f"r{r}_f{f}.parquet"
                df = pd.DataFrame({"task": task, "arm": ens["name"], "repeat": np.int32(r), "fold": np.int32(f),
                                   "seqn": parts[0].seqn, "y": parts[0].y.astype(np.int8), "p_raw": p, "p_cal": p,
                                   "scope_digest": "derived:fixed_prob_average"})
                atomic_write_parquet(out, df)
            made.append(f"{task}/{ens['name']}")
    return made


# ------------------------------------------------------------------ tables
def _restrict(d: pd.DataFrame, reps: list[int]) -> pd.DataFrame:
    return d[d.repeat.isin(reps)]


def arm_row(task, arm, d, estimand, probability="p_cal", n_boot=0, seed=0) -> dict:
    """One ladder row. For estimand "bagged" EVERY headline metric (AUROC + CI, AUPRC, Brier, log loss, calibration,
    prevalence, mean prediction) is computed from the participant-averaged probabilities; the repeat-wise
    model-procedure quantities are kept in separately labelled `repeatwise_*` columns."""
    agg = M.aggregate_cv(d, estimand=estimand, probability=probability, n_boot=n_boot, seed=seed)
    fm = M.fold_metrics(d, probability=probability)
    fold_sd = float(fm.auroc.std(ddof=1)) if len(fm) > 1 else float("nan")
    if estimand == "bagged":
        o = bag_predictions(d, probability)
        cal_y, cal_p = o.y.to_numpy(), o.p.to_numpy(float)
        auprc = {"auprc": M.auprc(cal_y, cal_p), "auprc_basis": "bagged participant-averaged probabilities",
                 "repeatwise_auprc_mean_fold_by_n": float(np.average(fm.auprc, weights=fm.n)),
                 "repeatwise_auprc_pooled": M.auprc(d.y.values, d[probability].values),
                 "repeatwise_fold_auroc_sd": fold_sd}
        extra = {}
    else:
        cal_y, cal_p = d.y.values, d[probability].values
        auprc = {"auprc_mean_fold_by_n": float(np.average(fm.auprc, weights=fm.n)),
                 "auprc_pooled": M.auprc(d.y.values, d[probability].values)}
        extra = {"fold_auroc_sd_split_variability": fold_sd}
    cal = M.calibration_summary(cal_y, cal_p)
    return {"task": task, "arm": arm, "estimand": estimand, "probability": probability,
            "repeats": ",".join(map(str, agg["repeats"])), "n_repeats": len(agg["repeats"]), "n_folds_per_repeat": int(d.fold.nunique()),
            "n": agg["n_participants"], "events": agg["events"], "prevalence": cal["prevalence"],
            "mean_prediction": cal["mean_prediction"], "auroc": agg["auroc"], "auroc_lo": agg.get("auroc_lo"),
            "auroc_hi": agg.get("auroc_hi"), **auprc, "brier": agg.get("brier"), "log_loss": agg.get("log_loss"),
            "calibration_intercept": cal["calibration_intercept"], "calibration_slope": cal["calibration_slope"],
            "calibration_status": cal["calibration_status"], **extra,
            "ci_note": "conditional participant bootstrap (fixed scores)"}


def ladder_table(run_dir: Path, tasks: list[str], ref_arm: str = "l2_tab__lr", repeats="common",
                 n_boot: int = 500, n_splits: int = 5, arms: list[str] | None = None, estimand: str = "mean-within-fold",
                 probability: str = "p_cal", seed: int = 0) -> pd.DataFrame:
    """Per task and arm: estimand-labelled AUROC (+conditional CI), AUPRC, prevalence, mean prediction, Brier, log loss,
    calibration intercept/slope, plus the paired difference vs `ref_arm` on the arms' common complete repeats.
    Raises ValueError for duplicate/conflicting predictions or labels that disagree between paired arms."""
    rows = []
    sm = load_split_manifest(run_dir)
    for task in tasks:
        names = arms or list_arms(run_dir, task)
        data = {}
        for a in names:
            d = _checked(run_dir, task, a, n_splits, sm)
            if d.empty:
                continue
            reps = complete_repeats(d, n_splits, sm, task)
            if not reps:
                continue
            data[a] = (d, reps)
        if not data:
            continue
        if isinstance(repeats, (list, tuple)):
            common = sorted(set(repeats))
        elif repeats == "common":
            common = sorted(set.intersection(*[set(r) for _, r in data.values()]))
        else:
            common = None
        ref = data.get(ref_arm)
        for a, (d, reps) in data.items():
            use = [r for r in reps if common is None or r in common]
            if not use:
                continue
            da = _restrict(d, use)
            row = arm_row(task, a, da, estimand, probability, n_boot, seed)
            if ref is not None and a != ref_arm:
                ruse = [r for r in use if r in ref[1]]
                if ruse:
                    db = _restrict(ref[0], ruse)
                    da2 = _restrict(d, ruse)
                    lab = da2[["seqn", "y"]].drop_duplicates().merge(db[["seqn", "y"]].drop_duplicates(), on="seqn")
                    if (lab.y_x != lab.y_y).any():
                        raise ValueError(f"{task}: labels of {a} and {ref_arm} disagree for {int((lab.y_x != lab.y_y).sum())} participants")
                    if set(da2.seqn) != set(db.seqn):
                        raise ValueError(f"{task}: {a} and {ref_arm} are not evaluated on the same participants")
                    c = M.compare_cv(da2, db, estimand=estimand, n_boot=max(n_boot, 1), seed=seed, probability=probability)
                    row.update({"ref_arm": ref_arm, "ref_repeats": ",".join(map(str, ruse)), "d_auroc_vs_ref": c["d_auroc"],
                                "d_lo": c.get("d_auroc_lo"), "d_hi": c.get("d_auroc_hi"),
                                "d_tail_compatibility": c.get("d_auroc_tail_compatibility"),
                                "d_p_centered_approx": c.get("d_auroc_p_centered_approx"), "d_brier_vs_ref": c.get("d_brier"),
                                "d_log_loss_vs_ref": c.get("d_log_loss"), "d_estimand": c["estimand"]})
            rows.append(row)
    return pd.DataFrame(rows)


def contrast_table(run_dir: Path, cfg: dict, n_boot: int = 10000, estimand: str = "mean-within-fold",
                   probability: str = "p_cal", repeats: str = "common", seed: int = 0, n_splits: int | None = None,
                   weights: pd.Series | None = None, replicate_draw=None) -> pd.DataFrame:
    """Prespecified comparison registry. Primary family = registry contrasts on the primary task (Holm applied to the
    approximate centered bootstrap p-values); same contrasts on other tasks = secondary; exploratory families follow
    prefixes. Every row carries a corrected repeated-CV t sensitivity for training/split uncertainty."""
    reg = cfg.get("comparisons", {})
    n_splits = n_splits or cfg["cv"]["n_splits"]
    sm = load_split_manifest(run_dir)
    rows = []
    tasks = list_tasks(run_dir)
    pairs = [(p["family"], p["contrast"], p["task"], p["arm_a"], p["arm_b"], p["question"])
             for p in registry_pairs(cfg, run_dir, tasks)]
    for fam, cid, t, a, b, q in pairs:
        da, db = _checked(run_dir, t, a, n_splits, sm), _checked(run_dir, t, b, n_splits, sm)
        base = {"family": fam, "contrast": cid, "task": t, "arm_a": a, "arm_b": b, "question": q, "estimand": estimand}
        if da.empty or db.empty:
            rows.append({**base, "status": "missing predictions (not run / incomplete)"}); continue
        ra, rb = complete_repeats(da, n_splits, sm, t), complete_repeats(db, n_splits, sm, t)
        reps = sorted(set(ra) & set(rb)) if repeats == "common" else sorted(set(ra) & set(rb) & set(range(100)))
        if not reps:
            rows.append({**base, "status": "no common complete repeat"}); continue
        da, db = _restrict(da, reps), _restrict(db, reps)
        w = None if weights is None else weights.reindex(np.unique(da.seqn)).to_numpy(float)
        c = M.compare_cv(da, db, estimand=estimand, n_boot=n_boot, seed=seed, probability=probability, weights=w,
                         replicate_weights=None if replicate_draw is None else replicate_draw(np.unique(da.seqn)))
        fa, fb = M.fold_metrics(da, probability=probability), M.fold_metrics(db, probability=probability)
        fd = fa.merge(fb, on=["repeat", "fold"], suffixes=("_a", "_b"))
        n_test = float(fd.n_a.mean())
        n_total = float(len(np.unique(da.seqn)))
        tcor = M.corrected_repeated_cv_t((fd.auroc_a - fd.auroc_b).to_numpy(), n_total - n_test, n_test)
        rows.append({**base, "status": "ok", "repeats": ",".join(map(str, reps)), "n": c["n_participants"],
                     "events": c["events"], "n_folds": c["n_folds"], "auroc_a": c["auroc_a"], "auroc_b": c["auroc_b"],
                     "d_auroc": c["d_auroc"], "d_auroc_lo": c.get("d_auroc_lo"), "d_auroc_hi": c.get("d_auroc_hi"),
                     "tail_compatibility": c.get("d_auroc_tail_compatibility"),
                     "p_centered_approx": c.get("d_auroc_p_centered_approx"), "n_valid_boot": c.get("n_valid_boot_auroc"),
                     "d_brier": c.get("d_brier"), "d_brier_lo": c.get("d_brier_lo"), "d_brier_hi": c.get("d_brier_hi"),
                     "d_log_loss": c.get("d_log_loss"), "inference": c["inference"],
                     "cvt_mean_fold_diff": tcor["mean"], "cvt_lo": tcor["lo"], "cvt_hi": tcor["hi"], "cvt_p_approx": tcor["p_approx"],
                     "cvt_n_fold_diffs": tcor["n_fold_diffs"], "cvt_status": tcor["status"],
                     "training_uncertainty_note": "corrected repeated-CV t (approximate); heavy arms with 1 repeat give limited evidence"})
    out = pd.DataFrame(rows)
    if len(out) and "p_centered_approx" in out:
        out["p_holm_primary"] = np.nan
        prim = (out.family == "primary") & out.p_centered_approx.notna()
        if prim.any():
            out.loc[prim, "p_holm_primary"] = M.holm(out.loc[prim, "p_centered_approx"].to_numpy())
        out["multiplicity_note"] = np.where(out.family == "primary", "Holm over the primary family (approximate conditional p)",
                                            "unadjusted; not part of the confirmatory family")
    return out


def calibration_table(run_dir: Path, tasks, n_splits=5, probability="p_cal", repeats="common") -> pd.DataFrame:
    rows = []
    sm = load_split_manifest(run_dir)
    for t in tasks:
        for a in list_arms(run_dir, t):
            d = _checked(run_dir, t, a, n_splits, sm)
            reps = complete_repeats(d, n_splits, sm, t)
            if not reps:
                continue
            d = _restrict(d, reps[:1] if repeats == "common" else reps)
            for prob in ("p_raw", "p_cal"):
                cal = M.calibration_summary(d.y.values, d[prob].values)
                for b in cal.pop("reliability_bins"):
                    rows.append({"task": t, "arm": a, "probability": prob, "repeats": ",".join(map(str, sorted(d.repeat.unique()))),
                                 **{k: v for k, v in cal.items()}, **{f"bin_{k}": v for k, v in b.items()}})
    return pd.DataFrame(rows)


def subgroup_table(run_dir: Path, ds, cfg: dict, arms_pairs: list[tuple[str, str, str]], n_boot: int = 500,
                   n_splits: int = 5, probability: str = "p_cal", seed: int = 0) -> pd.DataFrame:
    """Paired differences within age bands and within block observed / not-observed strata (same participants in
    both arms). Strata with < min_class_n per class are reported descriptively (no CI/p)."""
    min_n = cfg.get("report", {}).get("min_class_n", 20)
    bands = cfg.get("report", {}).get("age_bands", [[18, 39], [40, 59], [60, 200]])
    sm = load_split_manifest(run_dir)
    age = ds.tab["age"]
    strata = {f"age_{lo}-{hi if hi < 200 else ''}": age.between(lo, hi) for lo, hi in bands}
    for b in cfg.get("block_sets", {}).get("l2_blocks", []) + list(cfg.get("block_sets", {}).get("tierC_all", [])):
        if b in ds.avail:
            strata[f"{b}=observed"] = ds.avail[b]
            strata[f"{b}=absent"] = ~ds.avail[b]
    w = ds.survey["WTMEC2YR"] if ds.survey is not None and "WTMEC2YR" in ds.survey else None
    rows = []
    for task, a, b in arms_pairs:
        da, db = _checked(run_dir, task, a, n_splits, sm), _checked(run_dir, task, b, n_splits, sm)
        if da.empty or db.empty:
            continue
        reps = sorted(set(complete_repeats(da, n_splits, sm, task)) & set(complete_repeats(db, n_splits, sm, task)))
        if not reps:
            continue
        da, db = _restrict(da, reps), _restrict(db, reps)
        for name, mask in strata.items():
            ids = set(mask[mask].index) & set(da.seqn)
            sa, sb = da[da.seqn.isin(ids)], db[db.seqn.isin(ids)]
            if sa.empty:
                continue
            yy = sa.drop_duplicates("seqn").y
            n1, n0 = int(yy.sum()), int(len(yy) - yy.sum())
            row = {"task": task, "arm_a": a, "arm_b": b, "stratum": name, "repeats": ",".join(map(str, reps)), "n": len(yy),
                   "events": n1, "negatives": n0, "prevalence": n1 / len(yy) if len(yy) else np.nan,
                   "effective_n_mec": M.effective_n(w.reindex(list(ids)).dropna()) if w is not None else np.nan}
            if n1 < min_n or n0 < min_n:
                row.update(status=f"descriptive only (<{min_n} per class)", auroc_a=M.auroc(sa.y, sa[probability]),
                           auroc_b=M.auroc(sb.y, sb[probability]))
            else:
                c = M.compare_cv(sa, sb, n_boot=n_boot, seed=seed, probability=probability)
                row.update(status="ok", auroc_a=c["auroc_a"], auroc_b=c["auroc_b"], d_auroc=c["d_auroc"],
                           d_lo=c.get("d_auroc_lo"), d_hi=c.get("d_auroc_hi"), d_brier=c.get("d_brier"))
            rows.append(row)
    return pd.DataFrame(rows)


def survey_table(run_dir: Path, ds, cfg: dict, pairs, n_boot: int = 500, n_splits: int = 5, seed: int = 0,
                 design_full: pd.DataFrame | None = None) -> pd.DataFrame:
    """Survey-weighted sensitivity (MEC weight; and component weights for the observed subsample of subsample-based
    blocks, SAME participants in both arms). Rao-Wu rescaled bootstrap from the full design frame. Conditional on
    the selected wearable/complete-label cohort: not automatically transportable to all US adults."""
    sm = load_split_manifest(run_dir)
    rows = []
    if design_full is None:
        return pd.DataFrame(rows)
    weight_specs = [("WTMEC2YR", None)]
    for blk, spec in _feature_blocks().items():
        wcol = spec.get("weight")
        if wcol and wcol in design_full and blk in getattr(ds, "avail", {}):
            weight_specs.append((wcol, blk))
    for task, a, b in pairs:
        da, db = _checked(run_dir, task, a, n_splits, sm), _checked(run_dir, task, b, n_splits, sm)
        if da.empty or db.empty:
            continue
        reps = sorted(set(complete_repeats(da, n_splits, sm, task)) & set(complete_repeats(db, n_splits, sm, task)))
        if not reps:
            continue
        da, db = _restrict(da, reps), _restrict(db, reps)
        for wcol, blk in weight_specs:
            ids = np.unique(da.seqn)
            if blk is not None:
                ids = np.intersect1d(ids, ds.avail.index[ds.avail[blk]])
            wv = design_full[wcol].reindex(ids)
            ids = ids[(wv > 0).to_numpy()]
            if len(ids) < 50:
                rows.append({"task": task, "arm_a": a, "arm_b": b, "weight": wcol, "subsample_block": blk, "n": len(ids),
                             "status": "too few weighted participants"}); continue
            sa, sb = da[da.seqn.isin(ids)], db[db.seqn.isin(ids)]
            ids = np.unique(sa.seqn)
            try:
                draw, w = M.rao_wu_replicates(design_full, ids, wcol, seed)
            except ValueError as e:
                rows.append({"task": task, "arm_a": a, "arm_b": b, "weight": wcol, "status": str(e)}); continue
            c = M.compare_cv(sa, sb, n_boot=n_boot, seed=seed, weights=w, replicate_weights=lambda rng, B: draw(rng, B))
            yy = sa.drop_duplicates("seqn").sort_values("seqn").y.to_numpy()
            rows.append({"task": task, "arm_a": a, "arm_b": b, "weight": wcol, "subsample_block": blk, "status": "ok",
                         "repeats": ",".join(map(str, reps)), "n": len(ids), "events": int(yy.sum()),
                         "effective_n": M.effective_n(w), "weighted_prevalence": float(np.average(yy, weights=w)),
                         "auroc_a_w": c["auroc_a"], "auroc_b_w": c["auroc_b"], "d_auroc_w": c["d_auroc"],
                         "d_lo": c.get("d_auroc_lo"), "d_hi": c.get("d_auroc_hi"),
                         "method": "Rao-Wu rescaled bootstrap (stratum/PSU pairs, full design frame); weighted mean-within-fold AUROC",
                         "scope_note": "conditional on the analysed cohort; component weight only for its observed subsample"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ registry pairs and Tier C add-on increments
def _feature_blocks(feat_cfg: dict | None = None) -> dict:
    if feat_cfg is None:
        from .config import load_features
        feat_cfg = load_features()
    return {k: v for k, v in feat_cfg.get("blocks", {}).items() if isinstance(v, dict)}


def registry_pairs(cfg: dict, run_dir: Path, tasks: list[str] | None = None) -> list[dict]:
    """Every registered comparison as (family, contrast id, task, arm_a, arm_b, question, added_blocks).

    Exploratory entries are expanded over the CONFIGURED arms matching their prefix/suffix (and applicable to the task),
    not only over arms that happen to have predictions, so a registered contrast that was not run stays visible.
    `added_blocks` = blocks of arm_a absent from arm_b (non-empty for add-on contrasts such as Tier C)."""
    from .arms import resolve_arms
    reg = cfg.get("comparisons", {})
    try:
        spec = {a.name: a for a in resolve_arms(cfg, include_disabled=True)}
    except Exception:
        spec = {}
    tasks = list_tasks(run_dir) if tasks is None else tasks
    out = []
    for t in tasks:
        have = set(list_arms(run_dir, t))
        fam = "primary" if t == reg.get("primary_task") else "secondary"

        def added(a, b):
            """Blocks A adds to B, only for a true add-on: same model family (act + model + PAT size + options other
            than nothing) and B's blocks a strict subset of A's. Different families (e.g. L7 vs the L6 stack, whose
            inputs are its bases) are model comparisons, not add-ons."""
            if a not in spec or b not in spec:
                return []
            A, B = spec[a], spec[b]
            if (A.act, A.model, A.pat_size, A.options) != (B.act, B.model, B.pat_size, B.options):
                return []
            if not set(B.blocks) < set(A.blocks):
                return []
            return [blk for blk in A.blocks if blk not in B.blocks]

        for c in reg.get("contrasts", []):
            out.append({"family": fam, "contrast": c["id"], "task": t, "arm_a": c["a"], "arm_b": c["b"],
                        "question": c.get("question", ""), "added_blocks": added(c["a"], c["b"])})
        for e in reg.get("exploratory", []):
            cands = [n for n, a in spec.items() if a.tasks is None or t in a.tasks] if spec else []
            cands = sorted(set(cands) | have)
            for a in cands:
                if a.startswith(e["a_prefix"]) and a.endswith(e.get("a_suffix", "")) and a != e["b"] and "__ttrm_" not in a:
                    out.append({"family": "exploratory:" + e["id"], "contrast": f"{e['id']}:{a}", "task": t, "arm_a": a,
                                "arm_b": e["b"], "question": "exploratory", "added_blocks": added(a, e["b"])})
    return out


def addon_weight(blocks: list[str], feat_blocks: dict, design_cols) -> tuple[str | None, str]:
    """Documented weight for the population in which ALL `blocks` are observed: the blocks' component weight when
    they share one; WTMEC2YR when every block is measured in the full MEC sample; otherwise None (+ reason)."""
    ws = set()
    for blk in blocks:
        spec = feat_blocks.get(blk, {})
        if spec.get("weight"):
            ws.add(spec["weight"])
        elif spec.get("subsample"):
            return None, f"no documented component weight for subsample block {blk} (none invented)"
        else:
            ws.add("WTMEC2YR")
    sub = ws - {"WTMEC2YR"}
    if len(sub) > 1:
        return None, f"blocks carry different component weights {sorted(sub)}; no single documented weight"
    w = sub.pop() if sub else "WTMEC2YR"
    if w not in design_cols:
        return None, f"{w} absent from the design frame"
    return w, "documented component weight" if w != "WTMEC2YR" else "MEC weight (blocks measured in the full MEC sample)"


def addon_increment_table(run_dir: Path, ds, cfg: dict, n_boot: int = 500, n_splits: int = 5, probability: str = "p_cal",
                          seed: int = 0, design_full: pd.DataFrame | None = None, feat_cfg: dict | None = None,
                          tasks: list[str] | None = None) -> pd.DataFrame:
    """Incremental value of each registered add-on (arm_a = arm_b + added blocks) WITHIN the population where the added
    modality is observed (ds.avail), on IDENTICAL participants/folds/repeats in both arms. One row per (contrast,
    population): each added block observed, all added blocks observed (multi-block add-ons), and all added blocks
    absent (where the add-on carries no information; a check, not an effect). Strata with < min_class_n per class are
    descriptive (point estimates only); unrun/incomplete arms and empty populations are explicit rows. If
    `design_full` is given, a survey-weighted increment with the documented component weight (Rao-Wu) is added."""
    min_n = cfg.get("report", {}).get("min_class_n", 20)
    fb = _feature_blocks(feat_cfg)
    sm = load_split_manifest(run_dir)
    rows = []
    for pr in registry_pairs(cfg, run_dir, tasks):
        if not pr["added_blocks"]:
            continue
        t, a, b, add = pr["task"], pr["arm_a"], pr["arm_b"], pr["added_blocks"]
        base = {"family": pr["family"], "contrast": pr["contrast"], "task": t, "arm_a": a, "arm_b": b,
                "added_blocks": "+".join(add), "estimand": "mean-within-fold", "probability": probability}
        da, db = _checked(run_dir, t, a, n_splits, sm), _checked(run_dir, t, b, n_splits, sm)
        if da.empty or db.empty:
            rows.append({**base, "population": "-", "status": "missing predictions (not run / incomplete)"}); continue
        reps = sorted(set(complete_repeats(da, n_splits, sm, t)) & set(complete_repeats(db, n_splits, sm, t)))
        if not reps:
            rows.append({**base, "population": "-", "status": "no common complete repeat"}); continue
        da, db = _restrict(da, reps), _restrict(db, reps)
        if set(da.seqn) != set(db.seqn):
            raise ValueError(f"{t}: {a} and {b} are not evaluated on the same participants")
        missing_blk = [blk for blk in add if blk not in ds.avail]
        if missing_blk:
            rows.append({**base, "population": "-", "status": f"availability unknown for {missing_blk}"}); continue
        obs = {blk: ds.avail[blk].astype(bool) for blk in add}
        pops = [(f"{blk}=observed", obs[blk], [blk]) for blk in add]
        if len(add) > 1:
            pops.append(("all_added=observed", np.logical_and.reduce([obs[k] for k in add]), add))
        pops.append(("all_added=absent", ~np.logical_or.reduce([obs[k] for k in add]), None))
        for name, mask, wblocks in pops:
            mask = pd.Series(np.asarray(mask), index=ds.avail.index)
            ids = np.intersect1d(np.unique(da.seqn), mask.index[mask.to_numpy()])
            sa, sb = da[da.seqn.isin(ids)], db[db.seqn.isin(ids)]
            yy = sa.drop_duplicates("seqn").y
            n1, n0 = int(yy.sum()), int(len(yy) - yy.sum())
            row = {**base, "population": name, "repeats": ",".join(map(str, reps)), "n": int(len(yy)), "events": n1,
                   "negatives": n0, "ids_digest": ids_digest(ids)}
            if len(yy) == 0:
                rows.append({**row, "status": "no participants in population"}); continue
            if n1 < min_n or n0 < min_n:
                ra = M.aggregate_cv(sa, probability=probability) if n1 and n0 else {}
                rb = M.aggregate_cv(sb, probability=probability) if n1 and n0 else {}
                row.update(status=f"descriptive only (<{min_n} per class)", auroc_a=ra.get("auroc", np.nan),
                           auroc_b=rb.get("auroc", np.nan),
                           d_auroc=ra.get("auroc", np.nan) - rb.get("auroc", np.nan) if ra else np.nan)
            else:
                c = M.compare_cv(sa, sb, n_boot=n_boot, seed=seed, probability=probability)
                row.update(status="ok", auroc_a=c["auroc_a"], auroc_b=c["auroc_b"], d_auroc=c["d_auroc"],
                           d_lo=c.get("d_auroc_lo"), d_hi=c.get("d_auroc_hi"), d_brier=c.get("d_brier"),
                           d_brier_lo=c.get("d_brier_lo"), d_brier_hi=c.get("d_brier_hi"))
            if wblocks is not None:
                w, why = addon_weight(wblocks, fb, design_full.columns if design_full is not None else [])
                row.update(weight=w, weight_status=why)
                if design_full is not None and w is not None:
                    wv = design_full[w].reindex(ids)
                    idw = ids[(wv > 0).to_numpy()]
                    yw = sa[sa.seqn.isin(idw)].drop_duplicates("seqn").y
                    row["n_weighted"] = int(len(idw))
                    if int(yw.sum()) < min_n or int(len(yw) - yw.sum()) < min_n:
                        row["weighted_status"] = f"not estimated (<{min_n} per class with positive {w})"
                    else:
                        try:
                            draw, wts = M.rao_wu_replicates(design_full, np.unique(idw), w, seed)
                            cw = M.compare_cv(sa[sa.seqn.isin(idw)], sb[sb.seqn.isin(idw)], n_boot=n_boot, seed=seed,
                                              weights=wts, replicate_weights=lambda rng, B: draw(rng, B), probability=probability)
                            row.update(weighted_status="ok", effective_n=M.effective_n(wts), d_auroc_w=cw["d_auroc"],
                                       d_lo_w=cw.get("d_auroc_lo"), d_hi_w=cw.get("d_auroc_hi"))
                        except ValueError as e:
                            row["weighted_status"] = f"not estimated: {e}"
                elif design_full is None:
                    row["weighted_status"] = "not requested"
                else:
                    row["weighted_status"] = "not estimated: no documented weight"
            rows.append(row)
    return pd.DataFrame(rows)


def learning_curves(run_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((Path(run_dir) / "logs" / "fits").glob("*/*/*.json")):
        info = json.loads(p.read_text())
        task, arm, stem = p.parts[-3], p.parts[-2], p.stem
        for name, hist in (info.get("histories") or {}).items():
            for h in hist:
                rows.append({"task": task, "arm": arm, "job": stem, "phase": f"inner_select:{name}", **h})
        for key in ("supervised_history", "lora_history", "refit_head_history", "refit_ft_history", "pretrain_history"):
            for h in info.get(key) or []:
                rows.append({"task": task, "arm": arm, "job": stem, "phase": key, **h})
    return pd.DataFrame(rows)


def training_size_table(run_dir: Path) -> pd.DataFrame:
    """Actual fit / validation / outer-training sizes per fitted job for protocols that do not refit on the full outer
    training fold (L7 and its matched-training-size baseline). Older logs lack some fields (NaN), never imputed."""
    rows = []
    for p in sorted((Path(run_dir) / "logs" / "fits").glob("*/*/*.json")):
        info = json.loads(p.read_text())
        if "n_fit" not in info or "protocol" not in info:
            continue
        sp = info.get("inner_split") or {}
        n_outer = info.get("n_outer_train")
        if n_outer is None and isinstance(info.get("scope"), dict):
            n_outer = info["scope"].get("n_fit")
        rows.append({"task": p.parts[-3], "arm": p.parts[-2], "job": p.stem, "protocol": info["protocol"],
                     "n_outer_train": n_outer, "n_fit": info["n_fit"], "n_val": info.get("n_val"),
                     "fit_events": info.get("fit_events"), "val_events": info.get("val_events"), "n_test": info.get("n_test"),
                     "fit_share_of_outer_train": info["n_fit"] / n_outer if n_outer else np.nan,
                     "fit_ids_digest": sp.get("fit_ids_digest") or (info.get("inner_scope") or {}).get("fit_ids_digest"),
                     "unstable_selection": info.get("unstable_selection")})
    return pd.DataFrame(rows)


def read_jsonl(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in path.read_text().splitlines() if l.strip()])


def timing_summary(run_dir: Path) -> pd.DataFrame:
    """Per arm: fits, mean/total seconds, peak RSS, CPU, min available RAM, swap growth (None = unavailable)."""
    j = read_jsonl(Path(run_dir) / "logs" / "jobs.jsonl")
    if j.empty:
        return j
    for c in ("res_peak_tree_rss_mb", "res_mean_cpu_pct", "res_min_cpu_speed_limit", "res_peak_swap_gb",
              "res_min_sys_avail_gb", "res_swap_growth_gb"):
        if c not in j:
            j[c] = np.nan
    g = j.groupby("arm").agg(jobs=("arm", "size"), sec_mean=("res_seconds", "mean"), sec_total=("res_seconds", "sum"),
                             peak_rss_mb=("res_peak_tree_rss_mb", "max"), cpu_mean=("res_mean_cpu_pct", "mean"),
                             min_speed_limit=("res_min_cpu_speed_limit", "min"), peak_swap_gb=("res_peak_swap_gb", "max"),
                             min_avail_gb=("res_min_sys_avail_gb", "min"), max_swap_growth_gb=("res_swap_growth_gb", "max"))
    g["hours_total"] = g.sec_total / 3600
    return g.sort_values("sec_total", ascending=False)


def auroc_by_group(run_dir: Path, task: str, arm: str, groups: pd.Series, repeats: list[int] | None = (0,), n_splits: int = 5,
                   min_pos: int = 20) -> pd.DataFrame:
    """Mean-within-fold AUROC within strata (groups indexed by SEQN). Strata with < min_pos per class: NaN + flag."""
    d = _checked(run_dir, task, arm, n_splits)
    d = d[d.repeat.isin(list(repeats))] if repeats is not None else d
    d = d.assign(group=d.seqn.map(groups))
    rows = []
    for g, sub in d.groupby("group", observed=True):
        n1 = int(sub.drop_duplicates("seqn").y.sum()); n0 = int(sub.drop_duplicates("seqn").shape[0] - n1)
        ok = n1 >= min_pos and n0 >= min_pos
        rows.append({"group": g, "n": n1 + n0, "pos": n1, "auroc": M.aggregate_cv(sub)["auroc"] if ok else np.nan,
                     "status": "ok" if ok else f"descriptive (<{min_pos} per class)"})
    return pd.DataFrame(rows)
