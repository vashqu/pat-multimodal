"""Exploratory plan C: covariate redundancy of activity representations (depression cohort).

Plan: docs/EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md (frozen 2026-12-22, amendment 2). EXPLORATORY, post hoc.

C1  decode each of 14 L2 covariates from HAND / PAT-S / PAT-L (out-of-sample R^2 or AUROC) + permuted control.
C2  residualise the activity features on covariates inside every fit scope, then refit the activity-only outcome
    model (the original LR pipeline). Variant "raw" must reproduce the stored arm (gate G2).
C3  outcome model on activity-decoded covariates only (descriptive).

PAT embeddings are only ever read from the existing content-keyed cache (`Context.embedding_for`), whose lookup checks
meta equality and sha256. `forbid_encoding()` makes any attempt to encode raise (gate G1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import exploratory as E
from . import metrics as M
from .arms import make_scope
from .models.tabular import _n_inner, fit_predict_tabular, make_lr_pipeline

SEED0 = 20260311
TASK = "depression"
REPS = ("HAND", "PAT_S", "PAT_L")
STORED_ARM = {"HAND": "l3_act__lr", "PAT_S": "l4_probe_S__lr", "PAT_L": "l4_probe_L__lr"}
DEC_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
RES_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
OLS_ALPHA = 1e-6
G2_TOL = 1e-2       # amendment 3b (2026-12-22): max |dp_cal|; was 1e-6, then 1e-4; see IMPLEMENTATION_LOG
G2_TOL_AUC = 1e-3   # amendment 3b: per-fold |dAUROC|

# C1 targets (plan §4.1). NHANES codes: DMDEDUC2 4 = some college/AA, 5 = college graduate or above;
# DMDMARTL 1 = married, 6 = living with partner; ADFDSEC/food_security_adult 1 = full food security;
# DIQ010 1 = yes (2 = no, 3 = borderline).
C1_TARGETS: dict[str, tuple[str, str, object]] = {
    "age": ("continuous", "age", None),
    "male": ("binary", "male", None),
    "income_poverty_ratio": ("continuous", "income_poverty_ratio", None),
    "education_college": ("binary", "education", (4, 5)),
    "married_partner": ("binary", "marital", (1, 6)),
    "food_secure_full": ("binary", "food_security_adult", (1,)),
    "bmi": ("continuous", "bmi", None),
    "waist": ("continuous", "waist", None),
    "grip_kg": ("continuous", "grip_kg", None),
    "cotinine": ("continuous", "cotinine_ng_ml", None),
    "hypertension_told": ("binary", "hypertension_told", None),
    "diabetes_told": ("binary", "diabetes_told", (1,)),
    "comorbidity_count": ("continuous", "comorbidity_count", None),
    "hba1c": ("continuous", "hba1c", None),
}

GROUPS = {
    "res_demo": ["demo"],
    "res_ses": ["ses"],
    "res_body": ["anthro", "grip", "dxa"],
    "res_behav": ["tobacco", "substance"],
    "res_health": ["bp", "labs_core", "labs_fasting", "metals", "medical", "oral", "smell_taste", "cognition"],
}
VARIANTS = ["raw", "res_all", "res_all_ols", *GROUPS, "res_noise"]

C2_LABELS = {E.LABEL_DECREASE: "evidence of decrease", E.LABEL_IMPROVE: "evidence of increase",
             E.LABEL_UNCERTAIN: "uncertain", E.LABEL_NONE: "no demonstrated change"}


def job_seed(r: int, f: int) -> int:
    return SEED0 + 97 * r + f


def noise_seed(r: int, f: int) -> int:
    return 7919 + 97 * r + f


def forbid_encoding() -> None:
    """Gate G1: any PAT encoding attempt raises (embeddings must come from the verified cache)."""
    from .models import pat_keras

    def _no(*a, **k):
        raise RuntimeError("G1: PAT encoding attempted; the cached embedding was missing or failed verification")
    pat_keras.embed = _no
    pat_keras.embed_tokens = _no


# ------------------------------------------------------------------ targets
def target_vector(tab: pd.DataFrame, name: str) -> np.ndarray:
    kind, col, pos = C1_TARGETS[name]
    v = tab[col].to_numpy(float)
    if pos is None:
        if kind == "binary" and not set(np.unique(v[np.isfinite(v)])) <= {0.0, 1.0}:
            raise ValueError(f"{name}: binary target is not 0/1")
        return v
    out = np.where(np.isin(v, pos), 1.0, 0.0)
    out[~np.isfinite(v)] = np.nan
    return out


# ------------------------------------------------------------------ features per fit scope
class Provider:
    """Activity features for the outer fit and the inner fits of one (repeat, fold), exactly as the original arms
    build them: HAND = dataset columns; PAT = cached embedding of the scope (scaler fitted on the scope's fit ids)."""

    def __init__(self, rep: str, tv, ctx, tr: np.ndarray, te: np.ndarray, r: int, f: int, inner_splits):
        self.rep, self.tv, self.ctx, self.tr, self.te, self.r, self.f = rep, tv, ctx, tr, te, r, f
        self.inner_splits = inner_splits
        self._cache: dict = {}
        if rep == "HAND":
            self.A = tv.act_feature_matrix("primary")[0]
        else:
            self.size = rep.split("_")[1]
            self.scope = make_scope(tv, tr, repeat=r, fold=f, stage="outer_fit", exclude_task_rows=te)

    def _pat(self, fit_rows, out_rows, stage):
        sc = make_scope(self.tv, fit_rows, repeat=self.r, fold=self.f, stage=stage, parent=self.scope.digest)
        return np.asarray(self.ctx.embedding_for(self.size, sc, self.tv.rows[out_rows]))

    def outer(self) -> tuple[np.ndarray, np.ndarray]:
        if "outer" not in self._cache:
            if self.rep == "HAND":
                self._cache["outer"] = (self.A[self.tr], self.A[self.te])
            else:
                F = self._pat(self.tr, np.concatenate([self.tr, self.te]), "outer_fit")
                self._cache["outer"] = (F[:len(self.tr)], F[len(self.tr):])
        return self._cache["outer"]

    def inner(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Features of inner split i: (fit rows, validation rows), indices relative to `tr`."""
        if i not in self._cache:
            itr, iva = self.inner_splits[i]
            if self.rep == "HAND":
                self._cache[i] = (self.A[self.tr[itr]], self.A[self.tr[iva]])
            else:
                a, b = self.tr[itr], self.tr[iva]
                F = self._pat(a, np.concatenate([a, b]), "inner_fit")
                self._cache[i] = (F[:len(a)], F[len(a):])
        return self._cache[i]

    def inner_by_split(self, itr, iva):
        for i, (a, b) in enumerate(self.inner_splits):
            if np.array_equal(a, itr) and np.array_equal(b, iva):
                return self.inner(i)
        raise ValueError("inner split not among the fold's inner splits")


def inner_splits_for(y_tr: np.ndarray, seed: int, cfg: dict) -> list:
    """The inner splits fit_predict_tabular uses for the depression outcome (same k, shuffle and seed)."""
    k = _n_inner(y_tr, cfg.get("calibration", {}).get("inner_cv", cfg["tabular"]["lr"]["inner_cv"]))
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_tr)), y_tr))


# ------------------------------------------------------------------ residualiser
def covariate_preprocessor(cat_idx: list[int], n_cols: int) -> ColumnTransformer:
    num = [i for i in range(n_cols) if i not in set(cat_idx)]
    parts = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
    if cat_idx:
        parts.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                           OneHotEncoder(handle_unknown="ignore", sparse_output=False)), sorted(cat_idx)))
    return ColumnTransformer(parts, remainder="drop")


class Residualiser:
    """Fit on fit rows only: X -> median impute -> standardise; Z -> encoded design; multi-output ridge X ~ Z (alpha
    shared across outputs: efficient LOO/GCV over `alphas`, or a fixed alpha). transform returns X_std - Z_enc @ B."""

    def __init__(self, alphas=RES_ALPHAS, fixed_alpha: float | None = None, z_is_encoded: bool = False):
        self.alphas, self.fixed_alpha, self.z_is_encoded = list(alphas), fixed_alpha, z_is_encoded

    def fit(self, X, Z, cat_idx=()):
        X = np.asarray(X, float)
        self.xpre = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(X)
        Xs = self.xpre.transform(X)
        if self.z_is_encoded:
            self.zpre = None
            Ze = np.asarray(Z, float)
        else:
            self.zpre = covariate_preprocessor(list(cat_idx), Z.shape[1]).fit(Z)
            Ze = self.zpre.transform(Z)
        if self.fixed_alpha is not None:
            self.reg = Ridge(alpha=self.fixed_alpha).fit(Ze, Xs)
            self.alpha_ = self.fixed_alpha
        else:
            self.reg = RidgeCV(alphas=self.alphas).fit(Ze, Xs)
            self.alpha_ = float(self.reg.alpha_)
        R = Xs - self.reg.predict(Ze)
        self.diag_max_abs_corr = max_abs_corr(R, Ze)
        self.n_z_encoded = Ze.shape[1]
        return self

    def transform(self, X, Z):
        Xs = self.xpre.transform(np.asarray(X, float))
        Ze = np.asarray(Z, float) if self.zpre is None else self.zpre.transform(Z)
        return Xs - self.reg.predict(Ze)


def max_abs_corr(R: np.ndarray, Z: np.ndarray) -> float:
    Rc, Zc = R - R.mean(0), Z - Z.mean(0)
    rs, zs = np.sqrt((Rc ** 2).sum(0)), np.sqrt((Zc ** 2).sum(0))
    ok_r, ok_z = rs > 1e-12, zs > 1e-12
    if not ok_r.any() or not ok_z.any():
        return 0.0
    C = (Rc[:, ok_r] / rs[ok_r]).T @ (Zc[:, ok_z] / zs[ok_z])
    return float(np.abs(C).max())


# ------------------------------------------------------------------ C2 fit (one representation x variant x fold)
def c2_fit(prov: Provider, y: np.ndarray, Zfun, cat_idx, variant: str, cfg: dict, seed: int) -> tuple[np.ndarray, dict]:
    """Calibrated depression probabilities for the test rows. `Zfun(task_rows) -> covariate matrix` for this variant
    (None for raw). Residualiser refit in every inner fit and in the outer fit (training rows only)."""
    tr, te = prov.tr, prov.te
    Xtr, Xte = prov.outer()
    info: dict = {}
    np.random.seed(seed)
    if variant == "raw":
        inner = None if prov.rep == "HAND" else (lambda itr, iva: prov.inner_by_split(itr, iva))
        p = fit_predict_tabular("lr", Xtr, y[tr], Xte, cfg, [], seed, info=info, inner_features=inner)
        return p, {"alpha": None, "diag_max_abs_corr": None, "selected_C": info["selected_C"], "info": info}
    enc = variant == "res_noise"
    mk = (lambda: Residualiser(fixed_alpha=OLS_ALPHA, z_is_encoded=enc)) if variant == "res_all_ols" else \
         (lambda: Residualiser(z_is_encoded=enc))
    res = mk().fit(Xtr, Zfun(tr), cat_idx)
    Rtr, Rte = res.transform(Xtr, Zfun(tr)), res.transform(Xte, Zfun(te))
    inner_alphas = []

    def inner(itr, iva):
        Xa, Xb = prov.inner_by_split(itr, iva)
        ri = mk().fit(Xa, Zfun(tr[itr]), cat_idx)
        inner_alphas.append(ri.alpha_)
        return ri.transform(Xa, Zfun(tr[itr])), ri.transform(Xb, Zfun(tr[iva]))

    p = fit_predict_tabular("lr", Rtr, y[tr], Rte, cfg, [], seed, info=info, inner_features=inner)
    return p, {"alpha": res.alpha_, "inner_alphas": inner_alphas, "diag_max_abs_corr": res.diag_max_abs_corr,
               "n_z_encoded": res.n_z_encoded, "selected_C": info["selected_C"], "info": info}


# ------------------------------------------------------------------ C1 decoders
def _decoder(kind: str, h: float, cfg: dict, seed: int, n_features: int):
    if kind == "continuous":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=h))
    return make_lr_pipeline(cfg, [], n_features, seed, C=h)


def _dec_predict(m, kind, X):
    return m.predict(X) if kind == "continuous" else m.predict_proba(X)[:, 1]


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / sst) if sst > 0 else float("nan")


def _score(kind, y, p) -> float:
    if kind == "continuous":
        return r2(y, p)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def c1_decode(prov: Provider, t: np.ndarray, kind: str, cfg: dict, seed: int, permute_seed: int | None = None):
    """Tune on the fold's inner splits (complete cases on the target), refit on the outer training rows, predict the
    test rows with a finite target. With `permute_seed`, the training-row target is permuted (complete cases) before
    tuning and fitting; the test target is never permuted. Returns (test row mask, predictions, selected h)."""
    tr, te = prov.tr, prov.te
    t_tr = t[tr].copy()
    if permute_seed is not None:
        ok = np.flatnonzero(np.isfinite(t_tr))
        t_tr[ok] = t_tr[ok][np.random.default_rng(permute_seed).permutation(len(ok))]
    grid = DEC_ALPHAS if kind == "continuous" else [float(c) for c in cfg["tabular"]["lr"]["Cs"]]
    scores = np.full((len(prov.inner_splits), len(grid)), np.nan)
    for i, (itr, iva) in enumerate(prov.inner_splits):
        Xa, Xb = prov.inner(i)
        ma, mb = np.isfinite(t_tr[itr]), np.isfinite(t_tr[iva])
        for j, h in enumerate(grid):
            m = _decoder(kind, h, cfg, seed, Xa.shape[1]).fit(Xa[ma], t_tr[itr][ma])
            scores[i, j] = _score(kind, t_tr[iva][mb], _dec_predict(m, kind, Xb[mb]))
    best = int(np.nanargmax(np.nanmean(scores, axis=0)))
    Xtr, Xte = prov.outer()
    mtr, mte = np.isfinite(t_tr), np.isfinite(t[te])
    m = _decoder(kind, grid[best], cfg, seed, Xtr.shape[1]).fit(Xtr[mtr], t_tr[mtr])
    return mte, _dec_predict(m, kind, Xte[mte]), grid[best]


def c3_decoded(prov: Provider, targets: dict[str, np.ndarray], hsel: dict[str, float], cfg: dict, seed: int):
    """Decoded-covariate matrices: training rows cross-fitted over the fold's inner splits, test rows from decoders
    refit on all training rows. Decoders are trained on complete cases but predict every row."""
    tr, te = prov.tr, prov.te
    Dtr = np.full((len(tr), len(targets)), np.nan)
    Dte = np.full((len(te), len(targets)), np.nan)
    Xtr, Xte = prov.outer()
    for j, (name, t) in enumerate(targets.items()):
        kind = C1_TARGETS[name][0]
        h = hsel[name]
        for i, (itr, iva) in enumerate(prov.inner_splits):
            Xa, Xb = prov.inner(i)
            ma = np.isfinite(t[tr][itr])
            m = _decoder(kind, h, cfg, seed, Xa.shape[1]).fit(Xa[ma], t[tr][itr][ma])
            Dtr[iva, j] = _dec_predict(m, kind, Xb)
        mtr = np.isfinite(t[tr])
        m = _decoder(kind, h, cfg, seed, Xtr.shape[1]).fit(Xtr[mtr], t[tr][mtr])
        Dte[:, j] = _dec_predict(m, kind, Xte)
    if not (np.isfinite(Dtr).all() and np.isfinite(Dte).all()):
        raise ValueError("C3: non-finite decoded covariate")
    return Dtr, Dte


# ------------------------------------------------------------------ inference helpers
def _mwf_r2(cells, W) -> np.ndarray:
    """Mean over repeats of the mean over folds of weighted R^2; cells = [(repeat, idx, y, p)], W (B, n)."""
    by_rep: dict[int, list] = {}
    for r, idx, y, p in cells:
        w = W[:, idx]
        sw = w.sum(1, keepdims=True)
        ybar = (w * y).sum(1, keepdims=True) / sw
        sst = (w * (y - ybar) ** 2).sum(1)
        sse = (w * (y - p) ** 2).sum(1)
        by_rep.setdefault(r, []).append(np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1), np.nan))
    return np.mean([np.nanmean(np.vstack(v), axis=0) for v in by_rep.values()], axis=0)


def r2_contrast(da: pd.DataFrame, db: pd.DataFrame, n_boot: int, seed: int = 0, chunk: int = 250) -> dict:
    """Paired R^2(a) - R^2(b) (mean within fold). Plain participant bootstrap (continuous target) + corrected-t."""
    da, db, reps = E.paired_on_common(da.rename(columns={"pred": "p_cal"}), db.rename(columns={"pred": "p_cal"}))
    ids = np.sort(da.seqn.unique())
    pos = {int(s): i for i, s in enumerate(ids)}

    def cells(d):
        out = []
        for (r, f), g in d.sort_values("seqn").groupby(["repeat", "fold"]):
            out.append((int(r), np.array([pos[int(s)] for s in g.seqn]), g.y.to_numpy(float), g.p_cal.to_numpy(float)))
        return out
    ca, cb = cells(da), cells(db)
    one = np.ones((1, len(ids)))
    ra, rb = float(_mwf_r2(ca, one)[0]), float(_mwf_r2(cb, one)[0])
    rng = np.random.default_rng(seed)
    d, done = [], 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        W = M._strat_multiplicities(np.zeros(len(ids), int), bsz, rng, stratify=False).astype(float)
        d.append(_mwf_r2(ca, W) - _mwf_r2(cb, W))
        done += bsz
    d = np.concatenate(d)
    ok = np.isfinite(d)
    fa = pd.DataFrame([(r, f, r2(g.y, g.p_cal), len(g)) for (r, f), g in da.groupby(["repeat", "fold"])],
                      columns=["repeat", "fold", "r2", "n"])
    fb = pd.DataFrame([(r, f, r2(g.y, g.p_cal)) for (r, f), g in db.groupby(["repeat", "fold"])],
                      columns=["repeat", "fold", "r2"])
    fd = fa.merge(fb, on=["repeat", "fold"], suffixes=("_a", "_b"))
    n_test, n_total = float(fd.n.mean()), float(len(ids))
    t = M.corrected_repeated_cv_t((fd.r2_a - fd.r2_b).to_numpy(), n_total - n_test, n_test)
    lo, hi = float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5))
    return {"metric": "R2", "n": len(ids), "events": np.nan, "a": ra, "b": rb, "d": ra - rb, "d_lo": lo, "d_hi": hi,
            "p_centered_approx": M.centered_bootstrap_p(d[ok], ra - rb), "n_valid_boot": int(ok.sum()),
            "cvt_mean_fold_diff": t["mean"], "cvt_p_approx": t["p_approx"], "cvt_status": t["status"],
            "n_repeats": len(reps), "label": E.label(lo, hi, t["p_approx"], len(reps), t["mean"])}


def joint_auroc_boot(frames: dict[str, pd.DataFrame], n_boot: int, seed: int = 0, chunk: int = 250):
    """Mean-within-fold AUROC of several arms on identical (repeat, fold, seqn, y), with ONE shared label-stratified
    participant multiplicity matrix per replicate. Returns (observed dict, replicate dict of arrays)."""
    names = list(frames)
    ref = frames[names[0]]
    fss = {}
    for k in names:
        E.paired_on_common(ref, frames[k])          # raises unless identical (repeat, fold, seqn, y)
        fss[k] = M.FoldStructure(frames[k], None, "p_cal")
    y = fss[names[0]].y
    for k in names:
        if not np.array_equal(fss[k].ids, fss[names[0]].ids):
            raise ValueError("participant index differs between arms")
    one = np.ones((1, len(y)))
    obs = {k: float(fss[k].stats(one, 0)["auroc"][0]) for k in names}
    rng = np.random.default_rng(seed)
    reps = {k: [] for k in names}
    done = 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        W = M._strat_multiplicities(y, bsz, rng).astype(float)
        for k in names:
            reps[k].append(fss[k].stats(W, 0)["auroc"])
        done += bsz
    return obs, {k: np.concatenate(v) for k, v in reps.items()}


def fold_aurocs(d: pd.DataFrame) -> pd.Series:
    return M.fold_metrics(d).set_index(["repeat", "fold"]).auroc


def did(frames: dict[str, pd.DataFrame], pat: str, hand: str, n_boot: int, seed: int = 0) -> dict:
    """DiD = (AUC_res[pat] - AUC_res[hand]) - (AUC_raw[pat] - AUC_raw[hand]); frames keyed '<rep>|<variant>'."""
    keys = [f"{pat}|res_all", f"{hand}|res_all", f"{pat}|raw", f"{hand}|raw"]
    obs, bt = joint_auroc_boot({k: frames[k] for k in keys}, n_boot, seed)
    f = lambda v: (v[keys[0]] - v[keys[1]]) - (v[keys[2]] - v[keys[3]])
    o, d = f(obs), f(bt)
    ok = np.isfinite(d)
    fa = {k: fold_aurocs(frames[k]) for k in keys}
    fd = (fa[keys[0]] - fa[keys[1]]) - (fa[keys[2]] - fa[keys[3]])
    fm = M.fold_metrics(frames[keys[0]])
    n_test, n_total = float(fm.n.mean()), float(frames[keys[0]].seqn.nunique())
    t = M.corrected_repeated_cv_t(fd.to_numpy(), n_total - n_test, n_test)
    lo, hi = float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5))
    return {"contrast": f"DiD {pat} vs {hand}", "did": o, "lo": lo, "hi": hi,
            "gap_raw": obs[keys[2]] - obs[keys[3]], "gap_res_all": obs[keys[0]] - obs[keys[1]],
            "p_centered_approx": M.centered_bootstrap_p(d[ok], o), "n_valid_boot": int(ok.sum()),
            "cvt_mean_fold_diff": t["mean"], "cvt_p_approx": t["p_approx"], "cvt_status": t["status"],
            "label": C2_LABELS[E.label(lo, hi, t["p_approx"], fm.repeat.nunique(), t["mean"])]}


def share_removed(frames: dict[str, pd.DataFrame], rep: str, n_boot: int, seed: int = 0) -> dict:
    keys = [f"{rep}|raw", f"{rep}|res_all"]
    obs, bt = joint_auroc_boot({k: frames[k] for k in keys}, n_boot, seed)
    f = lambda v: (v[keys[0]] - v[keys[1]]) / (v[keys[0]] - 0.5)
    o, d = f(obs), f(bt)
    ok = np.isfinite(d)
    return {"rep": rep, "share_removed": float(o), "lo": float(np.percentile(d[ok], 2.5)),
            "hi": float(np.percentile(d[ok], 97.5)), "n_valid_boot": int(ok.sum()),
            "auroc_res_all_lo": float(np.percentile(bt[keys[1]], 2.5)),
            "auroc_res_all_hi": float(np.percentile(bt[keys[1]], 97.5))}
