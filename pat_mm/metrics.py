"""Metrics, calibration, and CONDITIONAL resampling inference for cross-fitted predictions (WP4).

Interpretation: participant bootstraps hold the fitted out-of-fold scores fixed. They quantify sampling variability
of the evaluation participants given those scores, NOT the variability from re-training on overlapping folds,
tuning or architecture selection. `bootstrap_tail_compatibility` is a descriptive tail fraction, not a calibrated
p-value; `p_centered_approx` is a separately named, approximate, conditional bootstrap test. Fold/repeat SDs
describe split variability, not independent-sample standard errors.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6


def auroc(y, p, sample_weight=None) -> float:
    y = np.asarray(y)
    if not (0 < y.sum() < len(y)):
        return float("nan")
    return float(roc_auc_score(y, p, sample_weight=sample_weight))


def auprc(y, p, sample_weight=None) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, p, sample_weight=sample_weight)) if y.sum() > 0 else float("nan")


def brier(y, p, sample_weight=None) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("Brier score requires probabilities in [0, 1]")
    return float(np.average((p - y) ** 2, weights=sample_weight))


def log_loss(y, p, sample_weight=None) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=sample_weight))


def effective_n(w) -> float:
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and (w ** 2).sum() > 0 else float("nan")


def weighted_auroc_pairwise(y, p, w) -> float:
    """sum_{i pos, j neg} w_i w_j (I[p_i > p_j] + .5 I[tie]) / (sum_pos w * sum_neg w), via sorting (O(n log n))."""
    num, den = _wauc(np.asarray(p, float), np.asarray(y, int), np.asarray(w, float)[None])
    return float(num[0] / den[0]) if den[0] > 0 else float("nan")


def summarize(y, p) -> dict:
    p = np.asarray(p, float)
    ok = np.all((p >= 0) & (p <= 1))
    return {"auroc": auroc(y, p), "auprc": auprc(y, p), "brier": brier(y, p) if ok else float("nan"),
            "prevalence": float(np.mean(y)), "mean_prediction": float(np.mean(p)), "n": int(len(y))}


# ------------------------------------------------------------------ calibration
def _wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def _logit_fit(y, x, offset=None, w=None, max_iter=100):
    """Newton-Raphson logistic regression with optional offset and weights (no penalty). Returns (coef, ok)."""
    X = np.column_stack([np.ones(len(y))] + ([x] if x is not None else []))
    off = np.zeros(len(y)) if offset is None else offset
    w = np.ones(len(y)) if w is None else w
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ b + off
        mu = expit(eta)
        W = w * mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        g = X.T @ (w * (y - mu))
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return b, False
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            return b, bool(np.all(np.abs(b) < 50))
    return b, False


def calibration_summary(y, p, sample_weight=None, n_bins: int = 10) -> dict:
    """Prevalence, mean prediction, Brier, log loss, calibration-in-the-large intercept (offset logistic model on
    logit p), joint intercept/slope (logit P(y) = a + b logit p), and quantile reliability bins with N/events and
    Wilson intervals. DIAGNOSTICS ONLY: never fed back into test predictions. Constant p or separation -> NaN + reason."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = None if sample_weight is None else np.asarray(sample_weight, float)
    z = logit(np.clip(p, EPS, 1 - EPS))
    out = {"n": int(len(y)), "events": int(y.sum()), "prevalence": float(np.average(y, weights=w)),
           "mean_prediction": float(np.average(p, weights=w)), "brier": brier(y, p, w), "log_loss": log_loss(y, p, w),
           "calibration_intercept": float("nan"), "calibration_slope": float("nan"),
           "calibration_slope_intercept": float("nan"), "calibration_status": "ok"}
    if len(np.unique(y)) < 2:
        out["calibration_status"] = "undefined:single_class"
    else:
        b0, ok0 = _logit_fit(y, None, offset=z, w=w)
        out["calibration_intercept"] = float(b0[0]) if ok0 else float("nan")
        if np.ptp(z) < 1e-9:
            out["calibration_status"] = "slope_undefined:constant_prediction"
        else:
            b1, ok1 = _logit_fit(y, z, w=w)
            if ok1:
                out["calibration_slope_intercept"], out["calibration_slope"] = float(b1[0]), float(b1[1])
            else:
                out["calibration_status"] = "slope_undefined:separation_or_nonconvergence"
        if not ok0:
            out["calibration_status"] += ";intercept_nonconvergence"
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    bins = []
    for k in range(max(len(edges) - 1, 1)):
        m = idx == k
        n_k, e_k = int(m.sum()), int(y[m].sum())
        lo, hi = _wilson(e_k, n_k)
        bins.append({"bin": k, "n": n_k, "events": e_k, "mean_p": float(p[m].mean()) if n_k else float("nan"),
                     "observed_rate": e_k / n_k if n_k else float("nan"), "obs_lo": lo, "obs_hi": hi})
    out["reliability_bins"] = bins
    return out


# ------------------------------------------------------------------ weighted AUROC kernel (vectorized over replicates)
def _wauc(score: np.ndarray, y: np.ndarray, W: np.ndarray):
    """Weighted Mann-Whitney numerator and denominator for each row of W (B, k). Ties count one half."""
    order = np.argsort(score, kind="mergesort")
    s, yy = score[order], y[order].astype(bool)
    Wo = W[:, order]
    _, start = np.unique(s, return_index=True)
    gp = np.add.reduceat(np.where(yy, Wo, 0.0), start, axis=1)
    gn = np.add.reduceat(np.where(~yy, Wo, 0.0), start, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    num = (gp * (below + 0.5 * gn)).sum(axis=1)
    den = gp.sum(axis=1) * gn.sum(axis=1)
    return num, den


# ------------------------------------------------------------------ simple paired bootstrap (single score vectors)
def _strat_multiplicities(y: np.ndarray, B: int, rng, stratify: bool = True) -> np.ndarray:
    n = len(y)
    if stratify:
        out = np.zeros((B, n), np.int32)
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            if len(idx) == 0:
                continue
            draw = idx[rng.integers(0, len(idx), (B, len(idx)))]
            flat = (np.arange(B)[:, None] * n + draw).ravel()
            out += np.bincount(flat, minlength=B * n).reshape(B, n).astype(np.int32)
        return out
    draw = rng.integers(0, n, (B, n))
    return np.bincount((np.arange(B)[:, None] * n + draw).ravel(), minlength=B * n).reshape(B, n).astype(np.int32)


def tail_compatibility(d: np.ndarray) -> float:
    """min(1, 2 min((1+#d<=0)/(B+1), (1+#d>=0)/(B+1))): descriptive, never exactly 0 at finite B."""
    d = np.asarray(d)
    B = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (B + 1), (1 + (d >= 0).sum()) / (B + 1))))


def centered_bootstrap_p(d: np.ndarray, d_obs: float) -> float:
    """Approximate conditional bootstrap p for H0: difference = 0 (centered at d_obs, plus-one corrected)."""
    d = np.asarray(d)
    return float((1 + (np.abs(d - d_obs) >= abs(d_obs) - 1e-15).sum()) / (len(d) + 1))


def bootstrap_ci(y, p, n_boot: int = 1000, seed: int = 0, metric=auroc, alpha: float = 0.05):
    """Conditional participant (label-stratified) bootstrap percentile CI for a single fixed score vector."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for c in range(0, n_boot, 500):
        M = _strat_multiplicities(y, min(500, n_boot - c), rng)
        if metric is auroc:
            num, den = _wauc(p, y, M.astype(float))
            vals.append(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
        else:
            vals.append(np.array([metric(np.repeat(y, m), np.repeat(p, m)) for m in M]))
    vals = np.concatenate(vals)
    return float(metric(y, p)), float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(y, p_a, p_b, n_boot: int = 1000, seed: int = 0, metric=auroc, alpha: float = 0.05) -> dict:
    """metric(a) - metric(b) for fixed paired scores; label-stratified participant bootstrap (conditional)."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a, float), np.asarray(p_b, float)
    rng = np.random.default_rng(seed)
    d = []
    for c in range(0, n_boot, 500):
        M = _strat_multiplicities(y, min(500, n_boot - c), rng).astype(float)
        if metric is auroc:
            na, da = _wauc(p_a, y, M)
            nb, db = _wauc(p_b, y, M)
            d.append(np.where((da > 0) & (db > 0), na / np.where(da > 0, da, 1) - nb / np.where(db > 0, db, 1), np.nan))
        else:
            d.append(np.array([metric(np.repeat(y, m.astype(int)), np.repeat(p_a, m.astype(int))) -
                               metric(np.repeat(y, m.astype(int)), np.repeat(p_b, m.astype(int))) for m in M]))
    d = np.concatenate(d)
    d = d[np.isfinite(d)]
    obs = metric(y, p_a) - metric(y, p_b)
    return {"diff": float(obs), "lo": float(np.percentile(d, 100 * alpha / 2)), "hi": float(np.percentile(d, 100 * (1 - alpha / 2))),
            "bootstrap_tail_compatibility": tail_compatibility(d), "p_centered_approx": centered_bootstrap_p(d, obs),
            "n_valid_boot": int(len(d)), "inference": "conditional on fixed scores; participant bootstrap"}


# ------------------------------------------------------------------ CV estimands with multiplicities
class FoldStructure:
    """Paired fold/repeat structure for one or two arms over a common participant index."""

    def __init__(self, df_a, df_b=None, probability: str = "p_cal"):
        import pandas as pd
        parts = [df_a] if df_b is None else [df_a, df_b]
        ids = np.unique(np.concatenate([d.seqn.to_numpy() for d in parts]))
        self.ids = ids
        pos = {int(s): i for i, s in enumerate(ids)}
        lab = pd.concat([d[["seqn", "y"]] for d in parts]).drop_duplicates()
        if lab.seqn.duplicated().any():
            raise ValueError("conflicting labels for the same participant")
        self.y = lab.set_index("seqn").y.reindex(ids).to_numpy().astype(int)
        self.cells = []                     # (repeat, fold, idx, score_a, score_b)
        keys = sorted(set(zip(df_a.repeat, df_a.fold)))
        for r, f in keys:
            a = df_a[(df_a.repeat == r) & (df_a.fold == f)].sort_values("seqn")
            sb = None
            if df_b is not None:
                b = df_b[(df_b.repeat == r) & (df_b.fold == f)].sort_values("seqn")
                if not np.array_equal(a.seqn.to_numpy(), b.seqn.to_numpy()):
                    raise ValueError(f"arms are not paired on repeat {r} fold {f}")
                sb = b[probability].to_numpy(float)
            idx = np.array([pos[int(s)] for s in a.seqn])
            self.cells.append((int(r), int(f), idx, a[probability].to_numpy(float), sb))
        self.repeats = sorted({c[0] for c in self.cells})
        self._bag = {}

    def bagged_scores(self, which: int = 0) -> np.ndarray:
        """Each participant's mean probability over the repeats (the BAGGED predictor). Requires exactly one
        prediction per participant in every repeat (complete repeats), so every participant averages the same R."""
        if which not in self._bag:
            tot, cnt = np.zeros(len(self.ids)), np.zeros(len(self.ids))
            for (r, f, idx, sa, sb) in self.cells:
                np.add.at(tot, idx, sa if which == 0 else sb)
                np.add.at(cnt, idx, 1)
            if not np.all(cnt == len(self.repeats)):
                raise ValueError("bagged estimand requires exactly one prediction per participant in every repeat")
            self._bag[which] = tot / cnt
        return self._bag[which]

    def stats(self, W: np.ndarray, which: int = 0, estimand: str = "mean-within-fold") -> dict:
        """Vectorized statistics for multiplicity/weight matrix W (B, n). which: 0 = arm a, 1 = arm b.

        estimand "bagged": AUROC, Brier and log loss of the participant-averaged probabilities (`bagged_scores`); the
        same multiplicities W resample participants jointly for both arms. Other estimands are repeat-wise
        (model-procedure) quantities averaged over repeats."""
        B = W.shape[0]
        if estimand == "bagged":
            s = self.bagged_scores(which)
            num, den = _wauc(s, self.y, W)
            wsum = W.sum(axis=1)
            pc = np.clip(s, EPS, 1 - EPS)
            return {"auroc": np.where(den > 0, num / np.where(den > 0, den, 1), np.nan),
                    "brier": (W * (s - self.y) ** 2).sum(axis=1) / wsum,
                    "log_loss": (W * -(self.y * np.log(pc) + (1 - self.y) * np.log(1 - pc))).sum(axis=1) / wsum}
        per_rep_auc, per_rep_brier, per_rep_ll = [], [], []
        part_loss_b = np.zeros((B, len(self.ids)))
        part_loss_l = np.zeros((B, len(self.ids)))
        cnt = np.zeros(len(self.ids))
        for r in self.repeats:
            num_t = np.zeros(B); den_t = np.zeros(B); eq_vals = []
            for (rr, f, idx, sa, sb) in self.cells:
                if rr != r:
                    continue
                s = sa if which == 0 else sb
                yy = self.y[idx]
                p = np.clip(s, EPS, 1 - EPS)
                cnt[idx] += 1
                part_loss_b[:, idx] += (p - yy) ** 2
                part_loss_l[:, idx] += -(yy * np.log(p) + (1 - yy) * np.log(1 - p))
                if estimand == "pooled":
                    continue
                num, den = _wauc(s, yy, W[:, idx])
                num_t += num; den_t += den
                eq_vals.append(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
            if estimand == "pooled":
                cells = [(idx, sa if which == 0 else sb) for (rr, f, idx, sa, sb) in self.cells if rr == r]
                idx = np.concatenate([c[0] for c in cells]); s = np.concatenate([c[1] for c in cells])
                num, den = _wauc(s, self.y[idx], W[:, idx])
                per_rep_auc.append(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
            elif estimand == "equal-fold":
                per_rep_auc.append(np.nanmean(np.vstack(eq_vals), axis=0))
            else:
                per_rep_auc.append(np.where(den_t > 0, num_t / np.where(den_t > 0, den_t, 1), np.nan))
        auc = np.mean(np.vstack(per_rep_auc), axis=0)
        out = {"auroc": auc}
        if cnt.max() > 0:
            ok = cnt > 0
            wsum = W[:, ok].sum(axis=1)
            out["brier"] = (W[:, ok] * part_loss_b[:, ok] / cnt[ok]).sum(axis=1) / wsum
            out["log_loss"] = (W[:, ok] * part_loss_l[:, ok] / cnt[ok]).sum(axis=1) / wsum
        return out


def compare_cv(df_a, df_b, *, estimand: str = "mean-within-fold", n_boot: int = 10000, seed: int = 0,
               probability: str = "p_cal", alpha: float = 0.05, weights=None, replicate_weights=None, chunk: int = 250) -> dict:
    """Paired comparison of two arms on IDENTICAL repeats/folds/participants.

    Point estimate: the chosen estimand on the observed data (multiplicity 1, or survey `weights`).
    Conditional CI: participants resampled with replacement (label-stratified), carrying ALL their fold/repeat
    predictions from BOTH arms; statistics recomputed with multiplicities. If `replicate_weights` (callable
    rng -> (chunk, n) weights aligned to the participant index) is given, it replaces the participant bootstrap
    (survey replicate design)."""
    fs = FoldStructure(df_a, df_b, probability)
    n = len(fs.ids)
    w0 = np.ones((1, n)) if weights is None else np.asarray(weights, float)[None]
    est_a, est_b = fs.stats(w0, 0, estimand), fs.stats(w0, 1, estimand)
    rng = np.random.default_rng(seed)
    da, db = {k: [] for k in est_a}, {k: [] for k in est_b}
    done = 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        if replicate_weights is not None:
            W = replicate_weights(rng, bsz)
        else:
            M = _strat_multiplicities(fs.y, bsz, rng).astype(float)
            W = M if weights is None else M * w0
        sa, sb = fs.stats(W, 0, estimand), fs.stats(W, 1, estimand)
        for k in sa:
            da[k].append(sa[k]); db[k].append(sb[k])
        done += bsz
    out = {"estimand": estimand, "n_participants": int(n), "events": int(fs.y.sum()), "repeats": fs.repeats,
           "n_folds": len({(c[0], c[1]) for c in fs.cells}), "probability": probability,
           "inference": "survey replicate weights" if replicate_weights is not None else
                        "conditional participant bootstrap (fixed cross-fitted scores; training variability excluded)"}
    for k in est_a:
        a = np.concatenate(da[k]); b = np.concatenate(db[k])
        d = a - b
        ok = np.isfinite(d)
        obs = float(est_a[k][0] - est_b[k][0])
        out[f"{k}_a"], out[f"{k}_b"], out[f"d_{k}"] = float(est_a[k][0]), float(est_b[k][0]), obs
        if ok.sum():
            out[f"d_{k}_lo"], out[f"d_{k}_hi"] = (float(np.percentile(d[ok], 100 * alpha / 2)), float(np.percentile(d[ok], 100 * (1 - alpha / 2))))
            out[f"{k}_a_lo"], out[f"{k}_a_hi"] = float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))
            out[f"d_{k}_tail_compatibility"] = tail_compatibility(d[ok])
            out[f"d_{k}_p_centered_approx"] = centered_bootstrap_p(d[ok], obs)
        out[f"n_valid_boot_{k}"] = int(ok.sum())
    return out


def aggregate_cv(df, *, estimand: str = "mean-within-fold", probability: str = "p_cal", n_boot: int = 0, seed: int = 0) -> dict:
    """Single-arm estimand (+ optional conditional bootstrap CI)."""
    fs = FoldStructure(df, None, probability)
    est = fs.stats(np.ones((1, len(fs.ids))), 0, estimand)
    out = {k: float(v[0]) for k, v in est.items()}
    out.update(estimand=estimand, repeats=fs.repeats, n_participants=len(fs.ids), events=int(fs.y.sum()))
    if n_boot:
        rng = np.random.default_rng(seed)
        vals = []
        for c in range(0, n_boot, 250):
            vals.append(fs.stats(_strat_multiplicities(fs.y, min(250, n_boot - c), rng).astype(float), 0, estimand)["auroc"])
        v = np.concatenate(vals)
        out["auroc_lo"], out["auroc_hi"] = float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
    return out


def fold_metrics(df, *, probability: str = "p_cal", sample_weight=None):
    """Per (repeat, fold) metrics with N/events; `sample_weight` = Series indexed by seqn (optional)."""
    import pandas as pd
    rows = []
    for (r, f), g in df.groupby(["repeat", "fold"]):
        w = None if sample_weight is None else sample_weight.reindex(g.seqn).to_numpy(float)
        y, p = g.y.to_numpy(), g[probability].to_numpy(float)
        rows.append({"repeat": int(r), "fold": int(f), "n": len(g), "events": int(y.sum()), "auroc": auroc(y, p, w),
                     "auprc": auprc(y, p, w), "brier": brier(y, p, w), "mean_prediction": float(np.average(p, weights=w)),
                     "prevalence": float(np.average(y, weights=w))})
    return pd.DataFrame(rows)


def corrected_repeated_cv_t(fold_diffs, n_train: float, n_test: float, alpha: float = 0.05) -> dict:
    """Nadeau-Bengio corrected resampled t on fold-level differences (approximation; limited independent split
    information): SE = sqrt((1/(K R) + n_test/n_train) s^2), df = K R - 1. Not an exact confidence theorem.

    `status` is "ok" only when the approximation is defined. Degenerate inputs never yield significance:
      undefined:invalid_sample_sizes   n_train / n_test not finite and > 0
      undefined:insufficient_finite    fewer than 2 finite fold differences
      undefined:all_zero_differences   every fold difference is exactly 0 (identical fold metrics); p = 1, CI = [0, 0]
      undefined:zero_variance          nonzero constant differences: no variance estimate, so no SE / CI / p
    Undefined rows carry NaN se/t/CI/p (except all-zero, which reports the trivially exact p = 1 and CI [0, 0])."""
    raw = np.asarray(fold_diffs, float).ravel()
    d = raw[np.isfinite(raw)]
    J = len(d)
    out = {"n_fold_diffs": J, "n_nonfinite_dropped": int(len(raw) - J), "mean": float(d.mean()) if J else float("nan"),
           "se": float("nan"), "t": float("nan"), "df": J - 1 if J else 0, "lo": float("nan"), "hi": float("nan"),
           "p_approx": float("nan"), "method": "Nadeau-Bengio corrected repeated-CV t (approximate)"}
    try:
        ntr, nte = float(n_train), float(n_test)
    except (TypeError, ValueError):
        ntr = nte = float("nan")
    if not (np.isfinite(ntr) and np.isfinite(nte) and ntr > 0 and nte > 0):
        return {**out, "status": "undefined:invalid_sample_sizes"}
    if J < 2:
        return {**out, "status": "undefined:insufficient_finite"}
    if np.all(d == 0):
        return {**out, "se": 0.0, "t": 0.0, "lo": 0.0, "hi": 0.0, "p_approx": 1.0, "status": "undefined:all_zero_differences"}
    s2 = d.var(ddof=1)
    se = float(np.sqrt((1 / J + nte / ntr) * s2))
    if not (np.isfinite(se) and se > 0):
        return {**out, "se": se, "status": "undefined:zero_variance"}
    t = float(d.mean() / se)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return {**out, "se": se, "t": t, "lo": float(d.mean() - q * se), "hi": float(d.mean() + q * se),
            "p_approx": float(2 * stats.t.sf(abs(t), J - 1)), "status": "ok"}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (NaNs stay NaN and are excluded from the family size)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if not m:
        return out
    order = ok[np.argsort(p[ok])]
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


# ------------------------------------------------------------------ survey replicate design
def rao_wu_replicates(design, domain_ids, weight_col: str, seed: int = 0):
    """Rao-Wu rescaled bootstrap from the FULL design frame (index SEQN; columns SDMVSTRA, SDMVPSU, weight).

    For each stratum with n_h >= 2 PSUs draw n_h - 1 PSUs with replacement; replicate weight of participants in PSU j
    = w * n_h / (n_h - 1) * m_hj. PSUs are identified by (stratum, PSU) pairs; PSUs without domain participants are
    still drawn (zero domain contribution). Singleton strata raise (a prespecified policy is required).
    Returns (function rng, B -> (B, n_domain) weights, base weights aligned to domain_ids)."""
    import pandas as pd
    d = design[["SDMVSTRA", "SDMVPSU", weight_col]].copy()
    d = d[d[weight_col].notna() & (d[weight_col] > 0)]
    strata = {}
    for (h, j), _ in d.groupby(["SDMVSTRA", "SDMVPSU"]):
        strata.setdefault(h, []).append(j)
    for h, js in strata.items():
        if len(js) < 2:
            raise ValueError(f"singleton design stratum {h}: prespecify a variance policy")
    dom = pd.Index(domain_ids)
    sub = d.reindex(dom)
    if sub[weight_col].isna().any():
        raise ValueError("domain participants without a positive weight in the design frame")
    w = sub[weight_col].to_numpy(float)
    psus = [(h, j) for h in sorted(strata) for j in sorted(strata[h])]
    col = {k: i for i, k in enumerate(psus)}
    psu_idx = np.array([col[k] for k in zip(sub.SDMVSTRA.to_numpy(), sub.SDMVPSU.to_numpy())])
    layout = [(np.array([col[(h, j)] for j in sorted(strata[h])]), len(strata[h])) for h in sorted(strata)]

    def draw(rng, B):
        M = np.empty((B, len(psus)))
        for cols, n_h in layout:
            counts = rng.multinomial(n_h - 1, np.full(n_h, 1.0 / n_h), size=B)
            M[:, cols] = counts * n_h / (n_h - 1)
        return w[None] * M[:, psu_idx]

    return draw, w
