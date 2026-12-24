"""Exploratory plan E: baseline ladder, wider penalty grid, pretraining controls and wear time
(docs/EXPLORATORY_PLAN_E_COMBINED_RUNS_2026-12-23.md). EXPLORATORY, post hoc. Reuses the original outcome pipeline and plan D."""
from __future__ import annotations

import gc
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import exploratory as E
from . import exploratory_c as C
from . import exploratory_d as D
from . import metrics as M
from .data import actigraphy as act
from .models.tabular import _n_inner, _predict, apply_calibrator, fit_sigmoid_calibrator, make_lr_pipeline

GRIDS = {"published": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
         "wide": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
BLOCK_GRID = {"block": [(c, r) for r in (1.0, 0.25, 4.0, 16.0) for c in (3e-4, 1e-3, 0.003, 0.01, 0.03, 0.1)]}   # E5: (C covariates, C activity / C covariates)
RESIDUAL = ["res_all", "res_all_ols"]       # E6: plan C residualisers (tuned ridge, near-OLS)
METALS = ["blood_cadmium", "blood_lead", "blood_mercury"]       # E7
ALONE = 0                                   # "step 0": activity features with no covariates
WEAR = ["n_valid_days", "valid_minutes_total", "frac_nonwear", "frac_unknown_wear", "frac_qc_flagged"]
SEEDS = [0, 1, 2, 3, 4]
UNTRAINED = [f"PAT_L_untrained_s{s}" for s in SEEDS]
ENCODERS = ["PAT_L_pretrained", *UNTRAINED, "PCA96"]
CONTROL_CELLS = [*((n, n, False) for n in ENCODERS), ("PCA96_var", "PCA96", True)]   # (cell, embedding file, one common scale)
N_PCA = 96
STORED = {**D.STORED, (ALONE, "HAND"): ("v3", "l3_act__lr"), (ALONE, "PAT_S"): ("v3", "l4_probe_S__lr"),
          (ALONE, "PAT_L"): ("gpu", "l4_probe_L__lr")}
STORED_C = "configs/plan_e_stored_C.json"    # C chosen in the main run, {task: {arm: [25 values, repeat by repeat]}} (scripts/30)
G2_STOP = 1e-2                              # per-fold |dAUROC| beyond which a run stops (set-up error, not rounding)
G3_TOL = 5e-3
E3_CONTRASTS = [("PAT-L minus untrained PAT-L (mean of 5 seeds)", ["PAT_L_pretrained"], UNTRAINED),
                ("PAT-L minus PCA (variances kept)", ["PAT_L_pretrained"], ["PCA96_var"]),
                ("PAT-L minus PCA (standardised)", ["PAT_L_pretrained"], ["PCA96"]),
                ("untrained PAT-L (mean of 5 seeds) minus handcrafted", UNTRAINED, ["HAND"]),
                ("PCA (variances kept) minus handcrafted", ["PCA96_var"], ["HAND"]),
                ("PCA (standardised) minus handcrafted", ["PCA96"], ["HAND"])]


# ------------------------------------------------------------------ outcome model, both grids from one set of inner fits
class CommonScaler:
    """Centre every column, then divide all of them by one number (root of the mean training variance). Keeps the relative
    variances of principal components, which StandardScaler would set equal. For complete numeric designs only."""

    def fit(self, X):
        self.mean_, self.scale_ = X.mean(axis=0), float(np.sqrt(X.var(axis=0).mean()))
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def weigh_activity(Z, pre, n_act: int, ratio: float):
    """Multiply the last `n_act` numeric columns of the preprocessed design (the activity block) by sqrt(ratio). In a ridge model this
    equals a separate inverse penalty C * ratio for that block."""
    if np.isnan(pre.named_transformers_["num"][0].statistics_[-n_act:]).any():
        raise ValueError("an activity column was dropped")          # the block would no longer be the last n_act numeric columns
    Z = Z.toarray() if hasattr(Z, "toarray") else Z.copy()
    stop = pre.output_indices_["num"].stop
    Z[:, stop - n_act:stop] *= np.sqrt(ratio)
    return Z


def fit_two_grids(X_tr, y_tr, X_te, cfg: dict, cat: list[int], seed: int, inner_features=None, grids: dict = GRIDS,
                  common_scale: bool = False, n_act: int = 0) -> dict:
    """`fit_predict_tabular("lr", ...)` for several C grids at once: each inner fold is scored once per distinct C, then C is
    selected separately inside every grid (`common_scale`: CommonScaler instead of the original preprocessing). Same splits, preprocessing, tie rule and calibration, so each grid gives the
    prediction the original function gives for that grid (tests/test_exploratory_e.py). A grid entry is C, or (C, ratio) with a separate
    penalty for the last `n_act` columns (`weigh_activity`). Returns {grid: (p_cal, selected entry)}."""
    y_tr = np.asarray(y_tr).astype(int)
    k = _n_inner(y_tr, cfg["calibration"]["inner_cv"])
    if k < 2:
        raise ValueError("fewer than two inner folds")
    allC = sorted({c for g in grids.values() for c in g})
    two = lambda c: isinstance(c, tuple)
    see = lambda Z, pre, c: weigh_activity(Z, pre, n_act, c[1]) if two(c) and c[1] != 1 else Z
    pre_of = lambda n: CommonScaler() if common_scale else make_lr_pipeline(cfg, cat, n, seed).named_steps["pre"]
    clf_of = lambda c, n: make_lr_pipeline(cfg, cat, n, seed, C=c[0] if two(c) else c).named_steps["clf"]
    oof, score = np.full((len(y_tr), len(allC)), np.nan), np.full((k, len(allC)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        for f, (itr, iva) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr)):
            Xa, Xb = inner_features(itr, iva) if inner_features else (X_tr[itr], X_tr[iva])
            pre = pre_of(Xa.shape[1])
            Za, Zb = pre.fit_transform(Xa), pre.transform(Xb)
            for j, c in enumerate(allC):
                oof[iva, j] = _predict(clf_of(c, Xa.shape[1]).fit(see(Za, pre, c), y_tr[itr]), see(Zb, pre, c))
                score[f, j] = roc_auc_score(y_tr[iva], oof[iva, j])
        mean, pre = score.mean(axis=0), pre_of(X_tr.shape[1])
        Ztr, Zte, done, out = pre.fit_transform(X_tr), pre.transform(X_te), {}, {}
        for name, g in grids.items():
            idx = [allC.index(c) for c in g]
            j = idx[int(np.argmax(mean[idx]))]
            if j not in done:
                p_raw = _predict(clf_of(allC[j], X_tr.shape[1]).fit(see(Ztr, pre, allC[j]), y_tr), see(Zte, pre, allC[j]))
                done[j] = apply_calibrator(p_raw, fit_sigmoid_calibrator(oof[:, j], y_tr))
            out[name] = (done[j], allC[j])
    return out


def stored_grids(C_main: float) -> dict:
    """Grids for a model that already exists in the main run. Its published-grid version is refitted at the C the main run selected (a grid with
    one value). "own" repeats the selection on this computer; it is only recorded next to G2, never used in a table (amendment 3)."""
    if C_main not in GRIDS["published"]:
        raise ValueError(f"C={C_main} is not in the published grid")
    return {"published": [C_main], "wide": GRIDS["wide"], "own": GRIDS["published"]}


def fit_cell(X_tab: np.ndarray, cat: list[int], act_name: str, prov, y, tr, te, cfg: dict, seed: int, common_scale: bool = False,
             grids: dict = GRIDS) -> dict:
    """One design (covariates and/or activity features), built per fit scope exactly as `arms.fit_predict` does. Without covariates the
    activity matrix is passed as it is: PAT embeddings are float32, and joining them to an empty float64 matrix would refit the stored
    PAT-alone models in another precision (plan E, amendment 2)."""
    join = lambda T, A: np.concatenate([T, A], axis=1) if T.shape[1] else A
    if act_name == "none":
        return fit_two_grids(X_tab[tr], y[tr], X_tab[te], cfg, cat, seed, grids=grids, common_scale=common_scale)
    Atr, Ate = prov.outer()
    inner = None
    if act_name != "HAND":
        def inner(itr, iva):
            Aa, Ab = prov.inner_by_split(itr, iva)
            return join(X_tab[tr[itr]], Aa), join(X_tab[tr[iva]], Ab)
    return fit_two_grids(join(X_tab[tr], Atr), y[tr], join(X_tab[te], Ate), cfg, cat, seed, inner,
                         grids=grids, n_act=Atr.shape[1])


def fit_residual(prov, y, Z, cat: list[int], variant: str, cfg: dict, seed: int) -> dict:
    """Plan C's `c2_fit` for `res_all` / `res_all_ols` (activity features with the covariates regressed out in every fit scope), both grids."""
    tr, te = prov.tr, prov.te
    fit = lambda X, rows: C.Residualiser(fixed_alpha=C.OLS_ALPHA if variant == "res_all_ols" else None).fit(X, Z[rows], cat)
    Xtr, Xte = prov.outer()
    out = fit(Xtr, tr)

    def inner(itr, iva):
        Xa, Xb = prov.inner_by_split(itr, iva)
        r = fit(Xa, tr[itr])
        return r.transform(Xa, Z[tr[itr]]), r.transform(Xb, Z[tr[iva]])
    return fit_two_grids(out.transform(Xtr, Z[tr]), y[tr], out.transform(Xte, Z[te]), cfg, [], seed, inner)


def pred_rows(res: dict, step, act_name: str, r: int, f: int, seqn, y) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"grid": g, "step": step, "act": act_name, "repeat": r, "fold": f, "seqn": seqn, "y": y, "p_cal": p,
                                    **({"selected_C": c[0], "ratio": c[1]} if isinstance(c, tuple) else {"selected_C": c})})
                      for g, (p, c) in res.items()], ignore_index=True)


# ------------------------------------------------------------------ encoders (E3)
def scaler_rows_2011(wk: dict, age: pd.Series, cfg: dict) -> np.ndarray:
    """2011-12 rows under the study's own eligibility rule: age >= 18 and enough valid wear (primary_qc)."""
    v = act.minute_valid(wk["x"], wk["wear"], wk["qc"], "primary_qc")
    ok = act.valid_days(v, cfg["cohort"]["min_valid_minutes"]) >= cfg["cohort"]["min_valid_days"]
    return np.flatnonzero(ok & (age.reindex(np.asarray(wk["seqn"], float)).to_numpy() >= 18))


def make_encoder(name: str):
    """Frozen PAT-L: released weights, or the untouched Keras initialisation drawn after seeding."""
    from .models import pat_keras as K
    from .utils.seed import set_seed
    if name == "PAT_L_pretrained":
        return K.load_encoder("L")
    set_seed(SEEDS[UNTRAINED.index(name)])
    return K.build_encoder("L")


def pooled(enc, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Mean over patch tokens of the last layer, as `pat_keras.embed`."""
    import keras
    inp = keras.layers.Input(shape=(X.shape[1],))
    m = keras.models.Model(inp, keras.layers.GlobalAveragePooling1D()(enc(inp)))
    out = m.predict(X, batch_size=batch_size, verbose=0).astype(np.float32)
    del m
    keras.backend.clear_session()
    gc.collect()
    return out


def fit_pca(Z: np.ndarray, n: int = N_PCA) -> PCA:
    return PCA(n, svd_solver="randomized", iterated_power=7, random_state=0).fit(Z)


def effective_dims(e: np.ndarray) -> float:
    """Participation ratio of the correlation-matrix eigenvalues: 1 = all columns carry one signal, n_columns = uncorrelated."""
    ev = np.linalg.eigvalsh(np.corrcoef(np.asarray(e, float).T)).clip(0)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def column_agreement(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of each embedding dimension between two versions of the same participants' embeddings."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


# ------------------------------------------------------------------ evaluation
def evaluate_cells(frames: dict[str, pd.DataFrame], contrasts: list, n_boot: int, seed: int = 41) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`contrasts`: (name, cells a, cells b); each side is the mean AUROC of its cells. One shared bootstrap draw. Two-criterion
    label; Holm over the rows. If a side has several cells (seeds), the contrast is also computed for each of them: the bootstrap
    and the t-test treat the seeds as fixed, so these columns show the seed-to-seed spread. Returns (AUROC per cell, contrasts)."""
    frames = {k: d.drop(columns=["grid", "step", "act", "selected_C"], errors="ignore").assign(p_raw=np.nan) for k, d in frames.items()}
    obs, bt = C.joint_auroc_boot(frames, n_boot, seed)
    folds = {k: C.fold_aurocs(d) for k, d in frames.items()}
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    auc = pd.DataFrame([{"cell": k, "auroc": obs[k], "lo": ci(bt[k])[0], "hi": ci(bt[k])[1]} for k in frames])
    avg = lambda v, ks: sum(v[k] for k in ks) / len(ks)

    def one(a, b):
        o, d, ref = avg(obs, a) - avg(obs, b), avg(bt, a) - avg(bt, b), frames[a[0]]
        t, (lo, hi) = D._cvt(avg(folds, a) - avg(folds, b), ref), ci(d)
        return {"auroc_a": avg(obs, a), "auroc_b": avg(obs, b), "d_auroc": o, "lo": lo, "hi": hi,
                "p_centered_approx": M.centered_bootstrap_p(d, o), "cvt_p_approx": t["p_approx"],
                "label": E.label(lo, hi, t["p_approx"], ref.repeat.nunique(), t["mean"])}
    rows = []
    for name, a, b in contrasts:
        row = {"contrast": name, **one(a, b)}
        if len(a) > 1 or len(b) > 1:
            each = [one([i], [j]) for i in a for j in b]
            ds = np.array([e["d_auroc"] for e in each])
            row |= {"n_seeds": len(ds), "seed_d_min": ds.min(), "seed_d_max": ds.max(), "seed_d_sd": ds.std(ddof=1),
                    "n_seeds_same_sign": int((np.sign(ds) == np.sign(row["d_auroc"])).sum()),
                    "n_seeds_same_label": sum(e["label"] == row["label"] for e in each)}
        rows.append(row)
    return auc, E.add_holm(pd.DataFrame(rows))


def grid_edge_shares(preds: pd.DataFrame) -> pd.DataFrame:
    """Share of outer folds whose selected C is the smallest / largest value of its grid."""
    one = preds.drop_duplicates(["grid", "step", "act", "repeat", "fold"])
    low, high = (one.grid.map({g: fn(v) for g, v in GRIDS.items()}) for fn in (min, max))
    return (one.assign(at_lower_edge=one.selected_C == low, at_upper_edge=one.selected_C == high).groupby(["grid", "step", "act"])
            .agg(at_lower_edge=("at_lower_edge", "mean"), at_upper_edge=("at_upper_edge", "mean"), median_C=("selected_C", "median"), n_folds=("fold", "size")).reset_index())


def evaluate_block(block: pd.DataFrame, l2_wide: pd.DataFrame, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """E5: L2 + activity with two penalties against L2 (wide grid), and PAT-L against handcrafted. Also the chosen ratios."""
    acts = D.ACTS[1:]
    fr = {f"L2 + {k}": block[block.act == k] for k in acts} | {"L2": l2_wide}
    con = [(f"L2 + {k} (two penalties) minus L2", [f"L2 + {k}"], ["L2"]) for k in acts]
    auc, con = evaluate_cells(fr, [*con, ("L2 + PAT_L minus L2 + HAND (two penalties)", ["L2 + PAT_L"], ["L2 + HAND"])], n_boot)
    sel = block.drop_duplicates(["act", "repeat", "fold"]).groupby(["act", "ratio", "selected_C"]).size().rename("n_folds").reset_index()
    return auc, con, sel


def evaluate_residual(res: pd.DataFrame, raw: pd.DataFrame, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """E6, one grid: AUROC after residualisation, change from the raw features, and the plan C difference-in-differences."""
    aucs, cons, dids = [], [], []
    clean = lambda d: d[["repeat", "fold", "seqn", "y", "p_cal"]].assign(p_raw=np.nan)
    for v in RESIDUAL:
        fr = {f"{k}|{w}": clean(d[(d.act == k) & (d.step == s)]) for k in D.ACTS[1:] for w, d, s in (("raw", raw, ALONE), ("res_all", res, v))}
        auc, con = evaluate_cells(fr, [(f"{k}: residualised minus raw", [f"{k}|res_all"], [f"{k}|raw"]) for k in D.ACTS[1:]], n_boot)
        aucs.append(auc.assign(variant=v)); cons.append(con.assign(variant=v))
        dids += [{**C.did(fr, k, "HAND", n_boot, 43), "variant": v} for k in ("PAT_L", "PAT_S")]
    return pd.concat(aucs), pd.concat(cons), pd.DataFrame(dids)


def evaluate_metals(preds: dict[str, np.ndarray], seqn, y, n_boot: int) -> pd.DataFrame:
    """E7 on 2011-12: `preds` holds L2, L2_HAND, L2_nometal, L2_HAND_nometal. Participant bootstrap only (one test set)."""
    fr = {k: pd.DataFrame({"repeat": 0, "fold": 0, "seqn": seqn, "y": y, "p_cal": p, "p_raw": np.nan}) for k, p in preds.items()}
    obs, bt = C.joint_auroc_boot(fr, n_boot, 47)
    inc = lambda v, s: v[f"L2_HAND{s}"] - v[f"L2{s}"]
    q = {**{f"AUROC {k}": (lambda v, k=k: v[k]) for k in fr}, "increment, all variables": lambda v: inc(v, ""),
         "increment, without blood metals": lambda v: inc(v, "_nometal"),
         "change in increment (without minus with metals)": lambda v: inc(v, "_nometal") - inc(v, ""),
         "L2 without minus with metals": lambda v: v["L2_nometal"] - v["L2"]}
    return pd.DataFrame([{"quantity": n, "value": f(obs), "lo": np.percentile(f(bt), 2.5), "hi": np.percentile(f(bt), 97.5)} for n, f in q.items()])
