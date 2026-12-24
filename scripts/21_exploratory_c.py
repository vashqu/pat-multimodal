"""Exploratory plan C (docs/EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md, frozen + amendment 2). EXPLORATORY.

Phases:
  fit   per (repeat, fold): C2 variants (raw first, gate G2 against the stored arm), C1 decoders (+ permuted
        control), C3 proxy model. One atomic checkpoint per fold; reruns skip finished folds.
  eval  10,000-replicate inference + tables (fewer replicates => files tagged PROVISIONAL).

Writes only to --out (default outputs/exploratory_c_v1). Reads the stored runs read-only. Never encodes PAT (G1).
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
from pat_mm import metrics as M
from pat_mm.arms import Context
from pat_mm.config import load_config
from pat_mm.cv import split
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.models.tabular import fit_predict_tabular
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.provenance import atomic_write_text

PLAN = ROOT / "docs/EXPLORATORY_PLAN_C_REDUNDANCY_2026-12-21.md"
PLAN_SHA = "e73f3a7460a1d0639b93813fe066e9dc09bafcde98231d7d82ef2c56b4014601"   # frozen + amendment 2

ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["fit", "eval", "all"], default="all")
ap.add_argument("--out", default=str(OUTPUTS / "exploratory_c_v1"))
ap.add_argument("--cache-dir", required=True, help="directory holding the PAT-S and PAT-L emb_*.npy/.json files")
ap.add_argument("--v3", default=str(OUTPUTS / "scientific_main_v3"))
ap.add_argument("--gpu", default=str(OUTPUTS / "scientific_gpu_v1_merged"))
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()

OUT, V3, GPU = Path(a.out), Path(a.v3), Path(a.gpu)
FINAL = a.repeats == 5 and a.n_boot >= 10000
TAG = "" if FINAL else f"__PROVISIONAL_rep{a.repeats}_boot{a.n_boot}"
(OUT / "folds").mkdir(parents=True, exist_ok=True)
(OUT / "audit").mkdir(parents=True, exist_ok=True)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if sha(PLAN) != PLAN_SHA:
    raise SystemExit(f"stop: plan hash {sha(PLAN)} != frozen {PLAN_SHA}")

cfg = load_config(V3 / "config_snapshot.yaml")
cfg_gpu = load_config(GPU / "config_snapshot.yaml")
for k in ("tabular", "calibration", "cv", "cohort"):
    if cfg.get(k) != cfg_gpu.get(k):
        raise SystemExit(f"stop: v3 and gpu configs differ in '{k}'")
for k in ("weight_set", "input_size", "input_rule", "probe"):
    if cfg["pat"][k] != cfg_gpu["pat"][k]:
        raise SystemExit(f"stop: v3 and gpu PAT configs differ in '{k}'")

ds = build_dataset(cfg, log=lambda *x: None)
ctx = Context(ds, cfg, embed_cache_dir=a.cache_dir, log=lambda *x: None)
C.forbid_encoding()
tv = TaskView(ds, C.TASK, cfg["tasks"][C.TASK])
z = np.load(V3 / "splits" / f"folds_{C.TASK}.npz")
if not (np.array_equal(z["seqn"], tv.seqn) and np.array_equal(z["y"], tv.y)):
    raise SystemExit("stop: dataset rows differ from the saved split")
if sha(V3 / "splits" / f"folds_{C.TASK}.npz") != sha(GPU / "splits" / f"folds_{C.TASK}.npz"):
    raise SystemExit("stop: v3 and gpu split files differ")
y = tv.y.astype(int)
n_splits = int(cfg["cv"]["n_splits"])

cols = tv.columns(cfg["block_sets"]["l2_blocks"])
Z_all = tv.tab_matrix(cols)
cat_all = [i for i, c in enumerate(cols) if ds.kinds.get(c) == "categorical"]
blocks_of = {}
for b in cfg["block_sets"]["l2_blocks"]:
    for c in ds.blocks[b]:
        blocks_of[c] = b
grp_cols = {}
for g, bl in C.GROUPS.items():
    idx = [i for i, c in enumerate(cols) if blocks_of[c] in bl]
    grp_cols[g] = (idx, [j for j, i in enumerate(idx) if i in set(cat_all)])
covered = sorted(i for g in grp_cols.values() for i in g[0])
if covered != list(range(len(cols))):
    raise SystemExit("stop: covariate groups do not partition the L2 columns exactly")
tab = ds.tab.iloc[tv.rows]
targets = {nm: C.target_vector(tab, nm) for nm in C.C1_TARGETS}

stored = {"HAND": E.load_checked(V3, C.TASK, C.STORED_ARM["HAND"]),
          "PAT_S": E.load_checked(V3, C.TASK, C.STORED_ARM["PAT_S"]),
          "PAT_L": E.load_checked(GPU, C.TASK, C.STORED_ARM["PAT_L"])}


# ------------------------------------------------------------------ fit phase
def fit_fold(r, f):
    tr, te = split(z["folds"], r, f)
    js = C.job_seed(r, f)
    isp = C.inner_splits_for(y[tr], js, cfg)
    n_enc = C.covariate_preprocessor(cat_all, len(cols)).fit(Z_all[tr]).transform(Z_all[tr]).shape[1]
    noise = np.random.default_rng(C.noise_seed(r, f)).standard_normal((len(y), n_enc))
    zfun = {"res_all": (lambda rows: Z_all[rows], cat_all), "res_all_ols": (lambda rows: Z_all[rows], cat_all),
            "res_noise": (lambda rows: noise[rows], [])}
    for g, (idx, cidx) in grp_cols.items():
        zfun[g] = ((lambda rows, idx=idx: Z_all[rows][:, idx]), cidx)
    c2, c1, c3, g2, diag = [], [], [], [], []
    base = {"seqn": tv.seqn[te], "y": y[te], "repeat": r, "fold": f}
    for rep in C.REPS:
        prov = C.Provider(rep, tv, ctx, tr, te, r, f, isp)
        for v in C.VARIANTS:
            zf, cidx = zfun.get(v, (None, []))
            p, meta = C.c2_fit(prov, y, zf, cidx, v, cfg, js)
            if v == "raw":
                s = stored[rep]
                s = s[(s.repeat == r) & (s.fold == f)].set_index("seqn").reindex(tv.seqn[te])
                dp = float(np.max(np.abs(s.p_cal.to_numpy() - p)))
                da = abs(M.auroc(y[te], p) - M.auroc(y[te], s.p_cal.to_numpy()))
                ok = bool(np.isfinite(dp) and dp <= C.G2_TOL and da <= C.G2_TOL_AUC)
                g2.append({"rep": rep, "arm": C.STORED_ARM[rep], "repeat": r, "fold": f, "max_abs_dp_cal": dp,
                           "abs_d_auroc": da, "selected_C": meta["selected_C"], "ok": ok})
                if not ok:
                    pd.DataFrame(g2).to_csv(OUT / "audit" / f"G2_FAILED_r{r}_f{f}.csv", index=False)
                    raise SystemExit(f"G2 failed: {rep} r{r} f{f} dp={dp:.2e} dAUC={da:.2e}")
            else:
                diag.append({"rep": rep, "variant": v, "repeat": r, "fold": f, "alpha": meta["alpha"],
                             "inner_alphas": ";".join(f"{x:g}" for x in meta["inner_alphas"]),
                             "n_z_encoded": meta["n_z_encoded"], "max_abs_corr_resid_z": meta["diag_max_abs_corr"],
                             "selected_C": meta["selected_C"]})
            c2.append(pd.DataFrame({**base, "p_cal": p, "rep": rep, "variant": v}))
        hsel = {}
        for j, (nm, t) in enumerate(targets.items()):
            kind = C.C1_TARGETS[nm][0]
            for perm in (False, True):
                ps = C.noise_seed(r, f) + 1000 + j if perm else None
                m, pred, h = C.c1_decode(prov, t, kind, cfg, js, permute_seed=ps)
                if not perm:
                    hsel[nm] = h
                c1.append(pd.DataFrame({"seqn": tv.seqn[te][m], "y": t[te][m], "repeat": r, "fold": f, "pred": pred,
                                        "rep": rep, "target": nm, "kind": kind, "permuted": perm, "h": h}))
        Dtr, Dte = C.c3_decoded(prov, targets, hsel, cfg, js)
        info = {}
        np.random.seed(js)
        p3 = fit_predict_tabular("lr", Dtr, y[tr], Dte, cfg, [], js, info=info)
        c3.append(pd.DataFrame({**base, "p_cal": p3, "rep": rep}))
    return {"c2": pd.concat(c2), "c1": pd.concat(c1), "c3": pd.concat(c3), "g2": pd.DataFrame(g2),
            "diag": pd.DataFrame(diag)}


if a.phase in ("fit", "all"):
    t0 = time.time()
    for r in range(a.repeats):
        for f in range(n_splits):
            ck = OUT / "folds" / f"r{r}_f{f}.pkl"
            if ck.exists():
                continue
            ts = time.time()
            res = fit_fold(r, f)
            tmp = ck.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(res, fh)
            os.replace(tmp, ck)
            log(f"r{r} f{f} done in {time.time() - ts:.0f}s; G2 max dp {res['g2'].max_abs_dp_cal.max():.1e}; "
                f"embed stats {ctx.stats}")
    if ctx.stats["embed_computed"] != 0:
        raise SystemExit("G1 failed: embeddings were computed")
    log(f"fit phase done in {(time.time() - t0) / 60:.1f} min")

# ------------------------------------------------------------------ eval phase
if a.phase in ("eval", "all"):
    cks = [OUT / "folds" / f"r{r}_f{f}.pkl" for r in range(a.repeats) for f in range(n_splits)]
    missing = [c.name for c in cks if not c.exists()]
    if missing:
        raise SystemExit(f"stop: missing fold checkpoints {missing}")
    parts = [pickle.load(open(c, "rb")) for c in cks]
    cat = lambda k: pd.concat([p[k] for p in parts], ignore_index=True)
    C2, C1, C3, G2, DG = cat("c2"), cat("c1"), cat("c3"), cat("g2"), cat("diag")
    if not G2.ok.all() or len(G2) != 3 * a.repeats * n_splits:
        raise SystemExit("stop: G2 incomplete or failed")
    atomic_write_text(OUT / "audit" / f"G2_refit_reproduction{TAG}.csv", G2.to_csv(index=False))
    atomic_write_text(OUT / f"C2_residualiser_diagnostics{TAG}.csv", DG.to_csv(index=False))
    B = a.n_boot

    # C1
    enc_rows, con_rows = [], []
    for nm, (kind, _, _) in C.C1_TARGETS.items():
        for rep in C.REPS:
            for perm in (False, True):
                d = C1[(C1.target == nm) & (C1.rep == rep) & (C1.permuted == perm)]
                if kind == "continuous":
                    cells = []
                    ids = np.sort(d.seqn.unique()); pos = {int(s): i for i, s in enumerate(ids)}
                    for (rr, ff), g in d.sort_values("seqn").groupby(["repeat", "fold"]):
                        cells.append((int(rr), np.array([pos[int(s)] for s in g.seqn]), g.y.to_numpy(float),
                                      g.pred.to_numpy(float)))
                    val = float(C._mwf_r2(cells, np.ones((1, len(ids))))[0])
                    ev = np.nan
                else:
                    val = M.aggregate_cv(d.rename(columns={"pred": "p_cal"}).assign(y=lambda x: x.y.astype(int)))["auroc"]
                    ev = int(d.drop_duplicates("seqn").y.sum())
                enc_rows.append({"target": nm, "kind": kind, "metric": "R2" if kind == "continuous" else "AUROC",
                                 "rep": rep, "permuted_control": perm, "value_mwf": val,
                                 "n": d.seqn.nunique(), "events": ev,
                                 "h_selected_median": float(d.drop_duplicates(["repeat", "fold"]).h.median())})
        for pat in ("PAT_L", "PAT_S"):
            da = C1[(C1.target == nm) & (C1.rep == pat) & (~C1.permuted)].drop(columns=["rep", "target", "kind", "permuted", "h"])
            db = C1[(C1.target == nm) & (C1.rep == "HAND") & (~C1.permuted)].drop(columns=["rep", "target", "kind", "permuted", "h"])
            if kind == "continuous":
                row = C.r2_contrast(da, db, B, seed=11)
            else:
                ca = da.rename(columns={"pred": "p_cal"}).assign(y=lambda x: x.y.astype(int), p_raw=np.nan)
                cb = db.rename(columns={"pred": "p_cal"}).assign(y=lambda x: x.y.astype(int), p_raw=np.nan)
                c = E.contrast(ca, cb, B, seed=11)
                row = {"metric": "AUROC", "n": c["n"], "events": c["events"], "a": c["auroc_a"], "b": c["auroc_b"],
                       "d": c["d_auroc"], "d_lo": c["d_auroc_lo"], "d_hi": c["d_auroc_hi"],
                       "p_centered_approx": c["p_centered_approx"], "n_valid_boot": c["n_valid_boot"],
                       "cvt_mean_fold_diff": c["cvt_mean_fold_diff"], "cvt_p_approx": c["cvt_p_approx"],
                       "cvt_status": c["cvt_status"], "n_repeats": c["n_repeats"], "label": c["label"]}
            con_rows.append({"family": "C1", "target": nm, "contrast": f"{pat} - HAND", **row})
        log(f"C1 {nm} done")
    enc = pd.DataFrame(enc_rows)
    con = E.add_holm(pd.DataFrame(con_rows))
    con["label_note"] = "'improvement' = the PAT representation encodes the covariate better than HAND"
    atomic_write_text(OUT / f"C1_encoding{TAG}.csv", enc.to_csv(index=False))
    atomic_write_text(OUT / f"C1_contrasts{TAG}.csv", con.to_csv(index=False))

    # C2
    frames = {f"{rep}|{v}": C2[(C2.rep == rep) & (C2.variant == v)].drop(columns=["rep", "variant"]).assign(p_raw=np.nan)
              for rep in C.REPS for v in C.VARIANTS}
    var_rows = []
    for rep in C.REPS:
        for v in C.VARIANTS:
            ag = M.aggregate_cv(frames[f"{rep}|{v}"], n_boot=B, seed=21)
            row = {"rep": rep, "variant": v, "auroc": ag["auroc"], "auroc_lo": ag["auroc_lo"], "auroc_hi": ag["auroc_hi"],
                   "n": ag["n_participants"], "events": ag["events"]}
            if v != "raw":
                c = E.contrast(frames[f"{rep}|{v}"], frames[f"{rep}|raw"], B, seed=22)
                row.update({"d_vs_raw": c["d_auroc"], "d_lo": c["d_auroc_lo"], "d_hi": c["d_auroc_hi"],
                            "p_centered_approx": c["p_centered_approx"], "cvt_p_approx": c["cvt_p_approx"],
                            "cvt_mean_fold_diff": c["cvt_mean_fold_diff"],
                            "label": C.C2_LABELS[c["label"]] if v == "res_all" else "descriptive (no label)"})
            var_rows.append(row)
        log(f"C2 {rep} done")
    var = pd.DataFrame(var_rows)
    main = E.add_holm(var[var.variant == "res_all"].copy())
    main["family"] = "C2-main"
    atomic_write_text(OUT / f"C2_variants{TAG}.csv", var.to_csv(index=False))
    atomic_write_text(OUT / f"C2_contrasts{TAG}.csv", main.to_csv(index=False))
    sh = pd.DataFrame([C.share_removed(frames, rep, B, seed=23) for rep in C.REPS])
    atomic_write_text(OUT / f"C2_share_removed{TAG}.csv", sh.to_csv(index=False))
    dd = E.add_holm(pd.DataFrame([C.did(frames, p, "HAND", B, seed=24) for p in ("PAT_L", "PAT_S")]))
    dd["family"] = "C2-DiD"
    atomic_write_text(OUT / f"C2_did{TAG}.csv", dd.to_csv(index=False))

    # C3
    c3_rows = []
    for rep in C.REPS:
        d3 = C3[C3.rep == rep].drop(columns=["rep"]).assign(p_raw=np.nan)
        c = E.contrast(d3, frames[f"{rep}|raw"], B, seed=31)
        c3_rows.append({"rep": rep, "auroc_proxy": c["auroc_a"], "auroc_raw": c["auroc_b"], "d_proxy_minus_raw": c["d_auroc"],
                        "d_lo": c["d_auroc_lo"], "d_hi": c["d_auroc_hi"], "label": "descriptive (no label)"})
    atomic_write_text(OUT / f"C3_proxy{TAG}.csv", pd.DataFrame(c3_rows).to_csv(index=False))

    import sklearn
    atomic_write_text(OUT / f"provenance{TAG}.json", json.dumps({
        "plan": str(PLAN.relative_to(ROOT)), "plan_sha256": PLAN_SHA, "final": FINAL, "n_boot": B, "repeats": a.repeats,
        "code_sha256": {p: sha(ROOT / p) for p in ["pat_mm/exploratory_c.py", "scripts/21_exploratory_c.py",
                                                    "pat_mm/exploratory.py", "pat_mm/metrics.py",
                                                    "pat_mm/models/tabular.py", "pat_mm/arms.py"]},
        "g2_max_dp_cal": float(G2.max_abs_dp_cal.max()), "g2_rows": len(G2),
        "embed_stats_last_fit": ctx.stats, "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "sklearn": sklearn.__version__, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")},
        indent=2))
    log("eval done")
