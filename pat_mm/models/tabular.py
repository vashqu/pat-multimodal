"""sklearn models for tabular / hand-crafted / embedding features (WP4).

lr  : Pipeline(ColumnTransformer[numeric: median impute (+ optional indicators) -> standardize;
               categorical: most-frequent impute -> one-hot(handle_unknown=ignore)] -> L2 LogisticRegression).
      The WHOLE pipeline is refit inside every inner fold of the C search (`make_lr` = GridSearchCV over the pipeline).
hgb : Pipeline(ColumnTransformer[categorical: OrdinalEncoder (unknown/missing -> NaN), numeric passthrough] ->
      HistGradientBoosting with an explicit categorical mask). Nominal codes are therefore never ordered thresholds.
Both default to UNWEIGHTED log loss (proper risk); `class_weight: balanced` is only a named sensitivity.

`fit_predict_tabular` = inner stratified K-fold on the outer-training rows only:
  * LR: every C is fitted on each inner-train part and scored on the inner-validation part (exact AUROC, mean over
    folds, as GridSearchCV); the selected C is refit on all outer-training rows.
  * HGB: fixed configuration, cross-fitted for calibration only.
  * The inner out-of-fold scores at the selected configuration (each produced by a model that never saw that
    participant) fit a sigmoid recalibration map; it is applied to the final refit's test scores. Its refit-vs-OOF
    distribution difference is a known limitation (evaluated by the calibration report). The outer test fold is
    never used for tuning, scaling, imputation, vocabulary fitting or calibration.
  * `inner_features(itr, iva)` lets callers rebuild features per inner fit (e.g. PAT embeddings whose scaler must be
    refit on the inner-training rows).
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

EPS = 1e-6


def make_lr_pipeline(cfg: dict, categorical_idx: list[int], n_features: int, seed: int = 0, C: float = 1.0,
                     options: dict | None = None) -> Pipeline:
    lr_cfg = {**cfg["tabular"]["lr"], **(options or {})}
    cat = sorted(set(categorical_idx))
    num_idx = [i for i in range(n_features) if i not in set(cat)]
    ind = bool(lr_cfg.get("add_missing_indicators", False))
    transformers = []
    if num_idx:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=ind), StandardScaler()), num_idx))
    if cat:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent", add_indicator=ind),
                                                  OneHotEncoder(handle_unknown="ignore")), cat))
    pre = ColumnTransformer(transformers, remainder="drop")
    clf = LogisticRegression(C=C, class_weight=lr_cfg.get("class_weight"), max_iter=lr_cfg.get("max_iter", 3000),
                             random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def make_lr(cfg: dict, categorical_idx: list[int], n_features: int, seed: int = 0, options: dict | None = None) -> GridSearchCV:
    """Fully nested C search: imputation, encoding and scaling are refit inside every inner fold."""
    lr_cfg = cfg["tabular"]["lr"]
    return GridSearchCV(make_lr_pipeline(cfg, categorical_idx, n_features, seed, options=options),
                        {"clf__C": list(lr_cfg["Cs"])},
                        cv=StratifiedKFold(lr_cfg["inner_cv"], shuffle=True, random_state=seed),
                        scoring="roc_auc", refit=True, n_jobs=1)


class HGBModel:
    """HistGradientBoosting with explicit nominal categories.

    fit(): drops columns with no observed value in THIS training fit (recorded in `dropped_`; such a column carries
    no information and would otherwise break binning), ordinal-encodes nominal columns from the training fit
    (unknown / missing -> NaN, i.e. HGB's missing branch) and passes an explicit categorical mask, so integer codes are
    never treated as ordered thresholds."""

    def __init__(self, params: dict, categorical_idx: list[int], seed: int = 0):
        self.params, self.categorical_idx, self.seed = params, sorted(set(categorical_idx)), seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.keep_ = np.flatnonzero(np.isfinite(X).any(axis=0))
        self.dropped_ = [int(i) for i in range(X.shape[1]) if i not in set(self.keep_)]
        cat = [i for i in self.categorical_idx if i in set(self.keep_)]
        self.cat_pos_ = [int(np.flatnonzero(self.keep_ == i)[0]) for i in cat]
        Xk = X[:, self.keep_]
        self.enc_ = None
        if self.cat_pos_:
            self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                       encoded_missing_value=np.nan).fit(Xk[:, self.cat_pos_])
        h = self.params
        mask = np.zeros(Xk.shape[1], bool); mask[self.cat_pos_] = True
        self.clf_ = HistGradientBoostingClassifier(
            max_depth=h["max_depth"], learning_rate=h["learning_rate"], max_iter=h["max_iter"],
            l2_regularization=h["l2_regularization"], min_samples_leaf=h["min_samples_leaf"],
            early_stopping=True, validation_fraction=h["validation_fraction"], n_iter_no_change=h["n_iter_no_change"],
            class_weight=h.get("class_weight"), random_state=self.seed,
            categorical_features=mask if mask.any() else None)
        self.clf_.fit(self._prep(Xk), y)
        self.n_iter_ = self.clf_.n_iter_
        return self

    def _prep(self, Xk):
        Xk = Xk.copy()
        if self.enc_ is not None:
            Xk[:, self.cat_pos_] = self.enc_.transform(Xk[:, self.cat_pos_])
        return Xk

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._prep(np.asarray(X, float)[:, self.keep_]))


def make_hgb(cfg: dict, seed: int = 0, categorical_idx: list[int] | None = None, n_features: int | None = None,
             options: dict | None = None) -> HGBModel:
    return HGBModel({**cfg["tabular"]["hgb"], **(options or {})}, categorical_idx or [], seed)


# ------------------------------------------------------------------ calibration
def fit_sigmoid_calibrator(p_oof: np.ndarray, y: np.ndarray) -> dict:
    """logit(P(y=1)) = a + b * logit(p). Fitted on training-only cross-fitted scores. Identity fallback (with reason)
    when scores are constant or one class is absent."""
    p_oof, y = np.asarray(p_oof, float), np.asarray(y, int)
    ok = np.isfinite(p_oof)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
        return {"a": 0.0, "b": 1.0, "status": "identity:insufficient_oof"}
    z = logit(np.clip(p_oof[ok], EPS, 1 - EPS))
    if np.ptp(z) < 1e-9:
        return {"a": float(logit(np.clip(y[ok].mean(), EPS, 1 - EPS)) - z[0]), "b": 1.0, "status": "intercept_only:constant_oof"}
    m = LogisticRegression(C=1e4, max_iter=1000).fit(z[:, None], y[ok])
    return {"a": float(m.intercept_[0]), "b": float(m.coef_[0, 0]), "status": "ok"}


def apply_calibrator(p: np.ndarray, cal: dict) -> np.ndarray:
    z = logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))
    return expit(cal["a"] + cal["b"] * z)


# ------------------------------------------------------------------ fit / predict
def _predict(m, X):
    return m.predict_proba(X)[:, 1]


def _n_inner(y: np.ndarray, k: int) -> int:
    counts = np.bincount(np.asarray(y, int), minlength=2)
    return int(min(k, counts.min()))


def fit_predict_tabular(model: str, X_tr, y_tr, X_te, cfg: dict, categorical_idx: list[int] | None = None, seed: int = 0,
                        info: dict | None = None, inner_features=None, options: dict | None = None,
                        final_features=None) -> np.ndarray:
    """Fit on (X_tr, y_tr) with nested tuning/cross-fitted calibration; return CALIBRATED test probabilities.

    `info` (optional dict) receives p_raw, selected hyperparameters, inner scores, calibrator and inner split digests.
    `inner_features(itr, iva) -> (X_itr, X_iva)` and `final_features() -> (X_tr, X_te)` override slicing for callers
    whose features must be refit per fit scope (PAT embeddings)."""
    categorical_idx = categorical_idx or []
    options = options or {}
    y_tr = np.asarray(y_tr).astype(int)
    info = {} if info is None else info
    k = _n_inner(y_tr, cfg.get("calibration", {}).get("inner_cv", cfg["tabular"]["lr"]["inner_cv"]))
    if model == "lr":
        if options.get("probe_tuning") == "fixed":
            grid = [float(cfg["pat"]["probe"]["fixed_C"])]
        else:
            grid = [float(c) for c in cfg["tabular"]["lr"]["Cs"]]
        build = lambda C, nf: make_lr_pipeline(cfg, categorical_idx, nf, seed, C=C, options=options)
    elif model == "hgb":
        grid = [None]
        build = lambda C, nf: make_hgb(cfg, seed, categorical_idx, nf, options=options)
    else:
        raise ValueError(f"unknown tabular model {model}")
    oof = np.full((len(y_tr), len(grid)), np.nan)
    fold_scores = np.full((max(k, 1), len(grid)), np.nan)
    splits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        if k >= 2:
            skf = StratifiedKFold(k, shuffle=True, random_state=seed)
            for f, (itr, iva) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr)):
                splits.append((itr, iva))
                Xa, Xb = inner_features(itr, iva) if inner_features else (X_tr[itr], X_tr[iva])
                for j, C in enumerate(grid):
                    m = build(C, Xa.shape[1]).fit(Xa, y_tr[itr])
                    oof[iva, j] = _predict(m, Xb)
                    if len(np.unique(y_tr[iva])) == 2:
                        fold_scores[f, j] = roc_auc_score(y_tr[iva], oof[iva, j])
            mean_scores = np.nanmean(fold_scores, axis=0) if np.isfinite(fold_scores).any() else np.zeros(len(grid))
            best = int(np.nanargmax(mean_scores)) if np.isfinite(mean_scores).any() else 0
        else:
            best, mean_scores = len(grid) // 2, np.full(len(grid), np.nan)
        Xf_tr, Xf_te = final_features() if final_features else (X_tr, X_te)
        final = build(grid[best], Xf_tr.shape[1]).fit(Xf_tr, y_tr)
        p_raw = _predict(final, Xf_te)
    cal = fit_sigmoid_calibrator(oof[:, best], y_tr) if k >= 2 else {"a": 0.0, "b": 1.0, "status": "identity:no_inner_cv"}
    p_cal = apply_calibrator(p_raw, cal) if cfg.get("calibration", {}).get("method", "sigmoid") == "sigmoid" else p_raw
    info.update({"p_raw": p_raw, "selected_C": grid[best], "inner_cv_folds": k,
                 "inner_mean_auroc": [None if not np.isfinite(s) else round(float(s), 5) for s in np.atleast_1d(mean_scores)],
                 "grid": grid, "calibrator": cal, "oof_selected": oof[:, best],
                 "inner_val_sizes": [int(len(v)) for _, v in splits],
                 "n_iter_hgb": int(final.n_iter_) if model == "hgb" else None,
                 "dropped_all_missing_columns": final.dropped_ if model == "hgb" else None})
    return p_cal
