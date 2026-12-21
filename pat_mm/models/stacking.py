"""L6: genuine nested out-of-fold stacking, trained INSIDE each outer-training fold (WP5).

For an outer fold (T, E):
  1. split T into `inner_splits` stratified folds V_1..V_k;
  2. for every base arm, fit its ENTIRE pipeline (scoped scaler/embeddings, tuning, early stopping, calibration) on
     T \\ V_j and predict V_j -> one aligned out-of-fold raw-probability vector per base over all of T;
  3. meta-model: unweighted logistic regression with intercept, fixed C, on clipped base LOGITS standardized with
     statistics of the meta-training rows (T) only;
  4. refit every base on all of T (identical to that base arm's own outer fit when scope/seed agree -> reused from
     the run's fit cache), predict E, apply the saved meta transform and head.
Outer-test rows never enter any inner model, scaler, embedding cache or meta fit. Test labels choose nothing.
Base RAW probabilities are stacked; the meta intercept/slopes act as the calibrator (no outer-test normalization).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .. import provenance as pv


def _base_fit(base_arm, task, ctx, a, b, seed, repeat, fold, stage):
    """Fit base arm on task rows `a`, predict rows `b`; returns raw probabilities (cached on the run context)."""
    from ..arms import fit_predict
    key = pv.digest({"arm": base_arm.spec_dict(), "fit": pv.ids_digest(task.seqn[a]), "pred": pv.ids_digest(task.seqn[b]),
                     "seed": int(seed), "task": task.name})
    hit = ctx.fit_cache.get(key)
    if hit is not None:
        return hit["p_raw"], {"cache": "hit", "stage": stage}
    p, info = fit_predict(base_arm, task, ctx, a, b, seed, repeat=repeat, fold=fold)
    p_raw = np.asarray(info.get("p_raw", p), float)
    ctx.fit_cache[key] = {"p_raw": p_raw, "p_cal": np.asarray(p, float)}
    return p_raw, {"cache": "miss", "stage": stage, "selected": info.get("selected"), "selected_C": info.get("selected_C")}


def register_base_prediction(ctx, base_arm, task, a, b, seed, p_raw, p_cal) -> None:
    """Runner hook: a finished base-arm outer job can be reused by L6 refits with the identical scope and seed."""
    key = pv.digest({"arm": base_arm.spec_dict(), "fit": pv.ids_digest(task.seqn[a]), "pred": pv.ids_digest(task.seqn[b]),
                     "seed": int(seed), "task": task.name})
    ctx.fit_cache[key] = {"p_raw": np.asarray(p_raw, float), "p_cal": np.asarray(p_cal, float)}


def fit_predict_stack(arm, task, ctx, tr, te, seed, scope, base_specs=None):
    from ..arms import resolve_arms
    cfg = ctx.cfg
    st = cfg.get("stacking", {})
    clip = float(st.get("clip", 1e-6))
    k = int(st.get("inner_splits", 3))
    by_name = {a.name: a for a in resolve_arms(cfg, include_disabled=True)}
    bases = base_specs or [by_name[n] for n in arm.bases]
    if not bases:
        raise ValueError(f"stack arm {arm.name} has no bases")
    y = task.y
    yT = y[tr]
    oof = np.full((len(tr), len(bases)), np.nan)
    inner_log = []
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    for j, (itr, iva) in enumerate(skf.split(np.zeros(len(tr)), yT)):
        a, b = tr[itr], tr[iva]
        if len(np.intersect1d(a, te)) or len(np.intersect1d(b, te)):
            raise AssertionError("outer-test rows inside an inner stacking fit")
        for m, base in enumerate(bases):
            p, info = _base_fit(base, task, ctx, a, b, seed + 1000 + j, scope.repeat, scope.outer_fold, f"stack_inner_{j}")
            oof[iva, m] = p
            inner_log.append({"inner_fold": j, "base": base.name, "n_fit": int(len(a)), "n_val": int(len(b)),
                              "fit_ids_digest": pv.ids_digest(task.seqn[a]), **{kk: vv for kk, vv in info.items() if vv is not None}})
    if not np.isfinite(oof).all():
        raise ValueError("incomplete inner OOF base predictions")
    Z = logit(np.clip(oof, clip, 1 - clip))
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd < 1e-9] = 1.0
    meta = LogisticRegression(C=float(st.get("meta_C", 0.1)), max_iter=1000).fit((Z - mu) / sd, yT)
    refit = np.full((len(te), len(bases)), np.nan)
    refit_info = []
    for m, base in enumerate(bases):
        p, info = _base_fit(base, task, ctx, tr, te, seed, scope.repeat, scope.outer_fold, "stack_refit")
        refit[:, m] = p
        refit_info.append({"base": base.name, **{kk: vv for kk, vv in info.items() if vv is not None}})
    Ze = logit(np.clip(refit, clip, 1 - clip))
    p = meta.predict_proba((Ze - mu) / sd)[:, 1]
    shift = [{"base": b.name, "oof_logit_mean": float(Z[:, m].mean()), "oof_logit_sd": float(Z[:, m].std()),
              "refit_test_logit_mean": float(Ze[:, m].mean()), "refit_test_logit_sd": float(Ze[:, m].std())}
             for m, b in enumerate(bases)]
    from ..metrics import auroc
    info = {"p_raw": p, "scope": scope.meta(), "bases": [b.name for b in bases],
            "meta_coef": meta.coef_.ravel().tolist(), "meta_intercept": float(meta.intercept_[0]),
            "meta_C": float(st.get("meta_C", 0.1)), "meta_feature_mean": mu.tolist(), "meta_feature_sd": sd.tolist(),
            "inner_oof_auroc": {b.name: auroc(yT, oof[:, m]) for m, b in enumerate(bases)},
            "inner_fits": inner_log, "refits": refit_info, "refit_vs_oof_shift": shift,
            "calibration_source": "meta-model intercept/slopes (fitted on inner OOF logits of outer-training rows)"}
    return p, info
