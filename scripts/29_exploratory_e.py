"""Exploratory plan E runner (docs/EXPLORATORY_PLAN_E_COMBINED_RUNS_2026-12-23.md). Runs on Colab.

  --phase check    data only: designs, splits, cached embedding keys, 2011-12 scaler cohort. Fits nothing.
  --phase encode   E3 encoders with the 2011-12 scaler (GPU). One file per encoder.
  --phase metals   E7: L2 and L2 + handcrafted, with and without blood metals, 2013-14 -> 2011-12 (four fits, gate included).
  --phase fit      --part wear | controls | ladder | resid (E6) | block (E5). One atomic checkpoint per (part, task, repeat, fold); reruns skip finished ones.
  --phase gate3    E3 gate, per task: PAT-L with the 2011-12 scaler against the stored fold-scaled PAT-L.
  --phase eval     10,000-replicate tables. Refuses to run on missing folds or mixed code versions.
Fit jobs are independent: several processes with different --part / --tasks / --repeats may run at the same time.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pat_mm import exploratory as E
from pat_mm import exploratory_c as C
from pat_mm import exploratory_d as D
from pat_mm import exploratory_e as X
from pat_mm import metrics as M
from pat_mm.config import load_config
from pat_mm.cv import split
from pat_mm.paths import OUTPUTS, ROOT
from pat_mm.provenance import atomic_write_text

PARTS = ["wear", "controls", "ladder", "resid", "block"]
part_tasks = lambda part, tasks: [t for t in tasks if part != "resid" or t == C.TASK]          # E6 is depression only, as plan C
ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["check", "encode", "metals", "fit", "gate3", "eval"], required=True)
ap.add_argument("--part", choices=PARTS)
ap.add_argument("--tasks", nargs="*", default=D.TASKS)
ap.add_argument("--repeats", nargs="*", type=int, default=list(range(5)))
ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
ap.add_argument("--cache-s", default=str(OUTPUTS / "scientific_main_v3/cache/emb"))
ap.add_argument("--cache-l", default=str(OUTPUTS / "scientific_gpu_v1_b/cache/emb"))
ap.add_argument("--out", default=str(OUTPUTS / "exploratory_e_v3"))
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--jobs", type=int, default=1)
a = ap.parse_args()
OUT, RUNS = Path(a.out), {"v3": OUTPUTS / "scientific_main_v3", "gpu": OUTPUTS / "scientific_gpu_v1_merged"}
PLAN = ROOT / "docs/EXPLORATORY_PLAN_E_COMBINED_RUNS_2026-12-23.md"
CODE = ["pat_mm/exploratory_e.py", "pat_mm/exploratory_d.py", "pat_mm/exploratory_c.py", "pat_mm/exploratory.py", "pat_mm/metrics.py",
        "pat_mm/models/tabular.py", "pat_mm/models/pat_keras.py", "pat_mm/arms.py", "pat_mm/temporal.py", "scripts/29_exploratory_e.py", X.STORED_C]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
VERSION = hashlib.sha256("".join(sha(ROOT / p) for p in [*CODE, PLAN.relative_to(ROOT)]).encode()).hexdigest()
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
ck = lambda part, t, r, f: OUT / "folds" / f"{part}_{t}_r{r}_f{f}.pkl"
emb_file = lambda name: OUT / "emb" / f"{name}.npz"


def load(part, t):
    parts = [pickle.load(open(ck(part, t, r, f), "rb")) for r in range(5) for f in range(5)]
    if {p["version"] for p in parts} != {VERSION}:
        raise SystemExit(f"stop: {part}/{t} checkpoints were made with other code or another plan")
    return parts, pd.concat([p["preds"] for p in parts], ignore_index=True)


def read_emb(name):
    z = np.load(emb_file(name))
    if str(z["version"]) != VERSION:
        raise SystemExit(f"stop: {name} was encoded with other code or another plan")
    return z


def need(parts, tasks):
    miss = [ck(p, t, r, f).name for p in parts for t in part_tasks(p, tasks) for r in range(5) for f in range(5) if not ck(p, t, r, f).exists()]
    if miss:
        raise SystemExit(f"stop: {len(miss)} fold checkpoints missing, e.g. {miss[:3]}")


# ---------------------------------------------------------------------------------------------------------------- gate G3, eval
def gate3():
    rows = []
    for t in a.tasks:
        p = load("controls", t)[1]
        new = p[(p.grid == "published") & (p.act == "PAT_L_pretrained")]
        old = E.load_checked(RUNS["gpu"], t, "l4_probe_L__lr")
        E.paired_on_common(new, old)
        x, y = (M.aggregate_cv(d)["auroc"] for d in (new, old))          # the paper's estimand
        rows.append({"task": t, "auroc_scaler_2011": x, "auroc_fold_scaler": y, "diff": x - y, "ok": abs(x - y) <= X.G3_TOL})
    return pd.DataFrame(rows)


def eval_task(t, g3_ok):
    parts, lad = load("ladder", t)
    out = {"G2": pd.concat([p["g2"] for p in parts]), 
           "E2_grid_edge": pd.concat([X.grid_edge_shares(d).assign(part=p) for p, d in (("ladder", lad), *((p, load(p, t)[1]) for p in ("controls", "wear")))])}
    alone = [("PAT_S alone minus HAND alone", ["PAT_S"], ["HAND"]), ("PAT_L alone minus HAND alone", ["PAT_L"], ["HAND"])]
    inc = {}
    for g in X.GRIDS:
        d = lad[lad.grid == g].drop(columns=["grid", "selected_C"])
        auc, ladder, change = D.evaluate(d[d.step != X.ALONE], a.n_boot)
        al = d[d.step == X.ALONE]
        auc0, con = X.evaluate_cells({k: v for k, v in al.groupby("act")}, alone, a.n_boot)
        auc = pd.concat([auc0.rename(columns={"cell": "act"}).assign(step=X.ALONE), auc], ignore_index=True)[auc.columns]
        con["a"], con["b"], con["step"] = con.contrast.str[:5], "HAND", X.ALONE
        inc[g] = E.add_holm(pd.concat([ladder, con.drop(columns="contrast")], ignore_index=True)) if g == "wide" else ladder
        if g == "published":
            out |= {"E1_auroc": auc, "E1_increments": ladder, "E1_ladder_change": change}
            ref = pd.concat([ladder, con], ignore_index=True)
        else:
            out |= {"E2_auroc": auc, "E2_increments": inc[g], "E2_ladder_change": change}
    m = ref.merge(inc["wide"], on=["step", "a", "b"], suffixes=("_published", "_wide"))
    out["E2_label_comparison"] = m[["step", "a", "b", *(f"{c}_{g}" for g in X.GRIDS for c in ("d_auroc", "lo", "hi", "label"))]].assign(
        label_changed=m.label_published != m.label_wide)
    wear = load("wear", t)[1]
    e4, e3a, e3c = [], [], []
    for g in X.GRIDS:
        w, l = wear[wear.grid == g], lad[lad.grid == g]
        fr = {"wear time alone": w[w.act == "WEAR"], "L2 + wear time": w[w.act == "L2_WEAR"], "L2": l[(l.step == 6) & (l.act == "none")]}
        auc, con = X.evaluate_cells(fr, [("L2 + wear time minus L2", ["L2 + wear time"], ["L2"])], a.n_boot)
        e4.append(pd.concat([auc, con.rename(columns={"contrast": "cell"})]).assign(grid=g))
        c = load("controls", t)[1]
        fr = {k: v for k, v in c[c.grid == g].groupby("act")} | {k: l[(l.step == X.ALONE) & (l.act == v)] for k, v in (
            ("HAND", "HAND"), ("PAT_L (fold scaler)", "PAT_L"))}
        auc, con = X.evaluate_cells(fr, X.E3_CONTRASTS, a.n_boot)
        e3a.append(auc.assign(grid=g, g3_ok=g3_ok)); e3c.append(con.assign(grid=g, g3_ok=g3_ok))
    out |= {"E4_wear": pd.concat(e4), "E3_auroc": pd.concat(e3a), "E3_contrasts": pd.concat(e3c)}
    auc, con, sel = X.evaluate_block(load("block", t)[1], lad[(lad.grid == "wide") & (lad.step == 6) & (lad.act == "none")], a.n_boot)
    out |= {"E5_auroc": auc, "E5_contrasts": con, "E5_selected": sel}
    if part_tasks("resid", [t]):
        rs = load("resid", t)[1]
        got = [[d.assign(grid=g) for d in X.evaluate_residual(rs[rs.grid == g], lad[lad.grid == g], a.n_boot)] for g in X.GRIDS]
        out |= {k: pd.concat(v) for k, v in zip(("E6_auroc", "E6_change", "E6_did"), zip(*got))}
        out["E6_grid_edge"] = X.grid_edge_shares(rs)
    log(f"{t} evaluated")
    return {k: v.assign(task=t) for k, v in out.items()}


if a.phase == "gate3":
    need(["controls"], a.tasks)
    g3 = gate3()
    atomic_write_text(OUT / "G3_scaler_gate.csv", g3.to_csv(index=False))
    print(g3.round(4).to_string(index=False))
    log("G3 passed in all tasks" if g3.ok.all() else f"G3 FAILED for {', '.join(g3.task[~g3.ok])}: E3 cannot be used to explain the paper's PAT-L "
        "result there. Everything else continues. Do not change the limit.")
    raise SystemExit(0)

if a.phase == "eval":
    need(PARTS, a.tasks)
    g3 = gate3()
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(eval_task, a.tasks, g3.ok.tolist()))
    tag = "" if a.n_boot >= 10000 and set(a.tasks) == set(D.TASKS) else f"__PROVISIONAL_boot{a.n_boot}"
    tabs = {k: pd.concat([r[k] for r in res if k in r]) for k in dict.fromkeys(k for r in res for k in r)} | {"G3_scaler_gate": g3}
    if not (OUT / "E7_metals.csv").exists() or json.loads((OUT / "E7_provenance.json").read_text())["version"] != VERSION:
        raise SystemExit("stop: E7 missing or made with other code; run --phase metals")
    g2 = tabs["G2"]
    if len(g2) != 25 * len(X.STORED) * len(a.tasks):
        raise SystemExit("stop: G2 incomplete")
    for k, v in tabs.items():
        atomic_write_text(OUT / f"{k}{tag}.csv", v.to_csv(index=False))
    atomic_write_text(OUT / f"provenance{tag}.json", json.dumps({
        "plan_sha256": sha(PLAN), "version": VERSION, "code_sha256": {p: sha(ROOT / p) for p in CODE}, "n_boot": a.n_boot, "tasks": a.tasks,
        "platform": platform.platform(), "g2_flagged": int((~g2.ok).sum()), "g2_max_dp_cal": float(g2.max_abs_dp_cal.max()),
        "g2_max_d_auroc": float(g2.abs_d_auroc.max()),
        "g2_own_C_differs": int((g2.own_C != g2.stored_C).sum()), "g2_max_d_auroc_own_C": float(g2.abs_d_auroc_own_C.max()), "g3_passed": dict(zip(g3.task, map(bool, g3.ok))),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
    log(f"eval done; G2 flagged {int((~g2.ok).sum())} of {len(g2)}; G3 passed in {int(g3.ok.sum())} of {len(g3)} tasks")
    raise SystemExit(0)

# ----------------------------------------------------------------------------------------------------------------- data
from pat_mm.arms import Context                                                                            # noqa: E402
from pat_mm.data.dataset import TaskView, build_dataset                                                    # noqa: E402

cfg, cfg_gpu = (load_config(RUNS[k] / "config_snapshot.yaml") for k in ("v3", "gpu"))
for k in ("tabular", "calibration", "cv", "cohort"):
    if cfg.get(k) != cfg_gpu.get(k):
        raise SystemExit(f"stop: v3 and gpu configs differ in '{k}'")
if cfg["run"]["seed"] != C.SEED0 or cfg["tabular"]["lr"]["Cs"] != X.GRIDS["published"]:
    raise SystemExit("stop: seed or published C grid differs from the stored runs")
ds = build_dataset(cfg, log=lambda *x: None)
views = {t: TaskView(ds, t, cfg["tasks"][t]) for t in D.TASKS}
union = np.unique(np.concatenate([v.rows for v in views.values()]))


if a.phase == "metals":
    from pat_mm import temporal as T
    from pat_mm.arms import build_matrix, resolve_arms, tabular_part
    from pat_mm.data import actigraphy as act
    TV = OUTPUTS / "temporal_2011_v1_gpu"
    dev, val = T.load_dataset(TV / "data/dev", act.build_week_arrays()), T.load_dataset(TV / "data/val", T.week_arrays_2011())
    comb, _ = T.combine(dev, val)                          # 2011-12 labels are masked while fitting
    tv, arms = TaskView(comb, C.TASK, cfg["tasks"][C.TASK]), {x.name: x for x in resolve_arms(cfg)}
    is_dev = np.isin(tv.seqn, dev.seqn)
    tr, te = np.flatnonzero(is_dev), np.flatnonzero(~is_dev)
    y11 = pd.read_parquet(TV / "data/LOCKED_val_labels_true.parquet").loc[tv.seqn[te], "depression"].to_numpy().astype(int)
    preds, info = {g: {} for g in X.GRIDS}, []
    for name, an in (("L2", "l2_tab__lr"), ("L2_HAND", "l3_tab_act__lr")):
        (M_, cat), cols = build_matrix(arms[an], tv, None), tabular_part(arms[an], tv)[2]
        drop = [cols.index(c) for c in X.METALS]
        keep = [i for i in range(M_.shape[1]) if i not in drop]
        for tag, idx in (("", list(range(M_.shape[1]))), ("_nometal", keep)):
            res = X.fit_two_grids(M_[tr][:, idx], tv.y[tr], M_[te][:, idx], cfg, [idx.index(c) for c in cat], cfg["run"]["seed"])
            for g, (p, c) in res.items():
                preds[g][name + tag] = p
                info.append({"model": name + tag, "grid": g, "selected_C": c, "n_columns": len(idx)})
        q = pd.read_parquet(TV / f"preds/main__depression__{an}.parquet").set_index("seqn").reindex(tv.seqn[te]).p_cal.to_numpy()
        dp, da = float(np.abs(q - preds["published"][name]).max()), abs(M.auroc(y11, q) - M.auroc(y11, preds["published"][name]))
        log(f"E7 gate {an}: max dp {dp:.1e}, dAUROC {da:.1e}{'' if dp <= C.G2_TOL and da <= C.G2_TOL_AUC else ' FLAGGED'}")
        if not (np.isfinite(dp) and da <= X.G2_STOP):
            raise SystemExit("stop: E7 does not reproduce the stored 2011-12 model")
        info[-1] |= {"gate_max_abs_dp": dp, "gate_abs_d_auroc": da}
    atomic_write_text(OUT / "E7_metals.csv", pd.concat([X.evaluate_metals(preds[g], tv.seqn[te], y11, a.n_boot).assign(grid=g) for g in X.GRIDS]).to_csv(index=False))
    atomic_write_text(OUT / "E7_predictions.csv", pd.concat([pd.DataFrame({"grid": g, "seqn": tv.seqn[te], **p}) for g, p in preds.items()]).to_csv(index=False))
    atomic_write_text(OUT / "E7_provenance.json", json.dumps({"version": VERSION, "n_boot": a.n_boot, "n_dev": len(tr), "n_val": len(te), "events_val": int(y11.sum()),
                                                              "fits": info}, indent=2))
    log("metals ok")
    raise SystemExit(0)


def scaler_2011():
    """(fit rows as NaN-masked minutes, fitted scaler) from 2011-12 adults with valid wear. No 2013-14 participant is used."""
    from pat_mm.data import actigraphy as act
    with np.load(ROOT / "data_proc/temporal_2011/mims_2011.npz") as z:
        wk = {k: z[k] for k in ("seqn", "x", "wear", "qc")}
    age = pd.read_sas(ROOT / "data_raw/nhanes_2011/DEMO_G.xpt").set_index("SEQN").RIDAGEYR
    rows = X.scaler_rows_2011(wk, age, cfg)
    if set(wk["seqn"][rows]) & set(ds.seqn):
        raise SystemExit("stop: a 2013-14 participant is in the scaler cohort")
    if len(rows) != 4536:
        raise SystemExit(f"stop: scaler cohort has {len(rows)} participants, the plan says 4,536")
    xr = act.pat_masked_rows(wk["x"], wk["qc"], rows)
    return xr, act.fit_pat_preprocessor(xr, np.arange(len(rows)), seqn=wk["seqn"][rows])


if a.phase == "encode":
    from pat_mm.data import actigraphy as act
    (OUT / "emb").mkdir(parents=True, exist_ok=True)
    todo = [n for n in X.ENCODERS if not (emb_file(n).exists() and read_emb(n))]
    if todo:
        x11, prep = scaler_2011()
        Z = prep.transform(act.pat_masked_rows(ds.act_x, ds.act_qc, union))
        for n in todo:
            t0, extra = time.time(), {}
            if n == "PCA96":
                pca = X.fit_pca(prep.transform(x11))
                e, extra = pca.transform(Z).astype(np.float32), {"explained": pca.explained_variance_ratio_}
            else:
                enc = X.make_encoder(n)
                extra = {"weights_sha256": hashlib.sha256(b"".join(w.tobytes() for w in enc.get_weights())).hexdigest()}
                e = X.pooled(enc, Z, int(cfg["pat"]["embed_batch_size"]))
                del enc
            if e.shape != (len(union), 96) or not np.isfinite(e).all() or (e.std(0) == 0).any():
                raise SystemExit(f"stop: {n}: bad embedding")
            tmp = OUT / "emb" / f"tmp_{n}.npz"
            np.savez(tmp, seqn=ds.seqn[union], e=e, version=VERSION, scaler=prep.params_digest, **extra)
            os.replace(tmp, emb_file(n))
            log(f"{n}: {len(e)} participants in {time.time() - t0:.0f}s")
    if len({str(read_emb(n).get("weights_sha256", n)) for n in X.ENCODERS}) != len(X.ENCODERS):
        raise SystemExit("stop: two encoders share the same weights")
    log("encode ok")
    raise SystemExit(0)

# ----------------------------------------------------------------------------------------------------------------- check, fit
C.forbid_encoding()                                   # PAT-S / PAT-L of the ladder come from the verified cache only (gate G1)
if a.phase == "check":
    xr, prep = scaler_2011()
    log(f"2011-12 scaler cohort: {len(xr)} adults with valid wear; {len(union)} participants to encode")
    del xr, prep
ctx = {"PAT_S": Context(ds, cfg, embed_cache_dir=a.cache_s, log=lambda *x: None),
       "PAT_L": Context(ds, cfg, embed_cache_dir=a.cache_l, log=lambda *x: None), "HAND": None}
ctx["PAT_L"]._preps = ctx["PAT_S"]._preps              # same data and scopes: each scaler (keyed by fit ids) is fitted once, not twice
part = a.part if a.phase == "fit" else "ladder"
if part is None:
    raise SystemExit("--phase fit needs --part")
(OUT / "folds").mkdir(parents=True, exist_ok=True)
emb, failed = {}, []
if part == "controls":
    for n in X.ENCODERS:
        z = read_emb(n)
        if not np.array_equal(z["seqn"], ds.seqn[union]):
            raise SystemExit(f"stop: {n}: participants differ from the dataset")
        emb[n] = np.full((len(ds.seqn), 96), np.nan, np.float32)
        emb[n][union] = z["e"]

for t in part_tasks(part, a.tasks):
    tv = views[t]
    z = np.load(RUNS["v3"] / "splits" / f"folds_{t}.npz")
    if not (np.array_equal(z["seqn"], tv.seqn) and np.array_equal(z["y"], tv.y)):
        raise SystemExit(f"stop: {t}: dataset rows differ from the saved split")
    if sha(RUNS["v3"] / "splits" / f"folds_{t}.npz") != sha(RUNS["gpu"] / "splits" / f"folds_{t}.npz"):
        raise SystemExit(f"stop: {t}: v3 and gpu split files differ")
    y = tv.y.astype(int)
    l2 = tv.columns(cfg["block_sets"]["l2_blocks"])
    is_cat = lambda cols: [i for i, c in enumerate(cols) if ds.kinds.get(c) == "categorical"]
    # design list: (step, activity name, covariate matrix, categorical columns, plain extra matrix or None)
    if part == "ladder":
        steps = {X.ALONE: [], **D.step_columns(ds.blocks, l2)}
        cells = [(s, act, tv.tab_matrix(c) if c else np.empty((len(y), 0)), is_cat(c))
                 for s, c in steps.items() for act in D.ACTS if c or act != "none"]
    elif part == "controls":
        cells = [(X.ALONE, cell, emb[n][tv.rows].astype(float), []) for cell, n, _ in X.CONTROL_CELLS]
    elif part == "block":
        cells = [(6, act, tv.tab_matrix(l2), is_cat(l2)) for act in D.ACTS[1:]]
    elif part == "resid":
        cells = [(v, act, tv.tab_matrix(l2), is_cat(l2)) for act in D.ACTS[1:] for v in X.RESIDUAL]
    else:
        W = ds.act_feats[X.WEAR].to_numpy(float)[tv.rows]
        cells = [(X.ALONE, "WEAR", W, []), (6, "L2_WEAR", np.concatenate([tv.tab_matrix(l2), W], axis=1), is_cat(l2))]
    C_main = json.loads((ROOT / X.STORED_C).read_text())["C"][t]
    common = {cell for cell, _, one in X.CONTROL_CELLS if one}
    stored = {k: E.load_checked(RUNS[run], t, arm) for k, (run, arm) in X.STORED.items()} if part == "ladder" else {}
    for r in a.repeats:
        for f in a.folds:
            if a.phase == "fit" and ck(part, t, r, f).exists():
                continue
            t0 = time.time()
            tr, te = split(z["folds"], r, f)
            js = C.job_seed(r, f)
            isp = C.inner_splits_for(y[tr], js, cfg)
            prov = {rep: C.Provider(rep, tv, ctx[rep], tr, te, r, f, isp) for rep in D.ACTS[1:]} if part in ("ladder", "resid", "block") else {}
            if a.phase == "check":
                for rep in ("PAT_S", "PAT_L"):          # raises (encoding forbidden) if any scope is not in the cache
                    prov[rep].outer(); [prov[rep].inner(i) for i in range(len(isp))]
                continue
            if part == "controls" and (t, r, f) == ("depression", 0, 0):          # label-free description of the encoders
                old = np.concatenate(C.Provider("PAT_L", tv, ctx["PAT_L"], tr, te, r, f, isp).outer())
                agree = X.column_agreement(emb["PAT_L_pretrained"][tv.rows][np.concatenate([tr, te])], old)
                atomic_write_text(OUT / "E3_encoder_check.csv", pd.DataFrame([{
                    "encoder": n, "effective_dims": X.effective_dims(emb[n][union]), "min_sd": emb[n][union].std(0).min(),
                    "median_r_with_fold_scaled": float(np.median(agree)) if n == "PAT_L_pretrained" else np.nan,
                    "min_r_with_fold_scaled": float(agree.min()) if n == "PAT_L_pretrained" else np.nan} for n in X.ENCODERS]).to_csv(index=False))
            preds, g2 = [], []
            for s, act, T, cat in cells:
                if part == "resid":
                    res = X.fit_residual(prov[act], y, T, cat, s, cfg, js)
                else:
                    c0 = C_main[X.STORED[s, act][1]][5 * r + f] if (s, act) in stored else None
                    res = X.fit_cell(T, cat, act if prov else "none", prov.get(act), y, tr, te, cfg, js, common_scale=act in common,
                                     grids=X.BLOCK_GRID if part == "block" else X.stored_grids(c0) if c0 is not None else X.GRIDS)
                own = res.pop("own", None)
                preds.append(X.pred_rows(res, s, act, r, f, tv.seqn[te], y[te]))
                if (s, act) in stored:
                    q = stored[s, act]
                    q = q[(q.repeat == r) & (q.fold == f)].set_index("seqn").reindex(tv.seqn[te]).p_cal.to_numpy()
                    p = res["published"][0]
                    dp, da = float(np.max(np.abs(q - p))), abs(M.auroc(y[te], p) - M.auroc(y[te], q))
                    g2.append({"task": t, "step": s, "act": act, "arm": X.STORED[s, act][1], "repeat": r, "fold": f, "max_abs_dp_cal": dp,
                               "abs_d_auroc": da, "stored_C": c0, "own_C": own[1], "abs_d_auroc_own_C": abs(M.auroc(y[te], own[0]) - M.auroc(y[te], q)),
                               "ok": bool(dp <= C.G2_TOL and da <= C.G2_TOL_AUC)})
                    if not (np.isfinite(dp) and da <= X.G2_STOP):
                        failed.append(f"{t} step {s} {act} r{r} f{f} dAUROC={da:.2e} C={res['published'][1]}")
                        log(f"G2 STOP: {failed[-1]}: does not reproduce the stored model; this fold is not saved")
            if not all(np.isfinite(x["max_abs_dp_cal"]) and x["abs_d_auroc"] <= X.G2_STOP for x in g2):
                continue                              # check the other folds too, then stop below: one run lists every failure
            tmp = ck(part, t, r, f).with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"preds": pd.concat(preds, ignore_index=True), "g2": pd.DataFrame(g2), "version": VERSION}, fh)
            os.replace(tmp, ck(part, t, r, f))
            ck(part, t, r, f).with_suffix(".sec").write_text(f"{time.time() - t0:.0f}")
            log(f"{part} {t} r{r} f{f} done in {time.time() - t0:.0f}s" + (
                f"; G2 max dp {max(x['max_abs_dp_cal'] for x in g2):.1e}, flagged {sum(not x['ok'] for x in g2)}" if g2 else ""))
    if any(c.stats["embed_computed"] for c in ctx.values() if c is not None):
        raise SystemExit("G1 failed: embeddings were computed")
    if not failed:
        log(f"{t}: {a.phase} {part} ok")
if failed:
    raise SystemExit(f"stop: {len(failed)} stored model(s) not reproduced: " + "; ".join(failed))
