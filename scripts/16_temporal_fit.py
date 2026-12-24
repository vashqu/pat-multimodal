"""TV1 step 2: gate V1, full-development fits -> 2011-12 predictions, criterion-2 subsample refits, prediction lock.

Plan: docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md. Reads ONLY masked validation labels (all 0 where
ascertained), so no step here can use 2011-12 outcomes. Writes predictions + LOCK manifest (sha256) to
outputs/temporal_2011_v1/preds/. No metric on 2011-12 data is computed here.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pat_mm import exploratory as E, provenance as pv, temporal as T     # noqa: E402
from pat_mm.arms import Context, build_matrix, fit_predict, make_scope, resolve_arms, tabular_part  # noqa: E402
from pat_mm.config import load_config                                     # noqa: E402
from pat_mm.cv import split                                               # noqa: E402
from pat_mm.data import actigraphy as act                                 # noqa: E402
from pat_mm.data.dataset import TaskView, build_dataset                   # noqa: E402
from pat_mm.models.tabular import fit_predict_tabular                     # noqa: E402
from pat_mm.paths import OUTPUTS, ROOT                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-sub", type=int, default=100)
ap.add_argument("--tasks", default="depression,ssri,benzo,sleep_disorder,sleep_abnormal")
ap.add_argument("--skip-subsamples", action="store_true")
a = ap.parse_args()
FINAL = a.n_sub == 100 and not a.skip_subsamples
TAG = "" if FINAL else f"__PROVISIONAL_nsub{0 if a.skip_subsamples else a.n_sub}"

OUT, V3 = OUTPUTS / "temporal_2011_v1", OUTPUTS / "scientific_main_v3"
PRED = OUT / f"preds{TAG}"
ARMS_NOW = ["l0_demo__lr", "l1_ses__lr", "l2_tab__lr", "l2_tab__hgb", "l3_act__lr", "l3_tab_act__lr",
            "l4_probe_S__lr", "l4_probe_tab_S__lr",
            "l4_probe_L__lr", "l4_probe_tab_L__lr"]          # PAT-L: docs/TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md
ARMS_SUB = ["l2_tab__lr", "l3_tab_act__lr", "l4_probe_tab_S__lr", "l3_act__lr", "l4_probe_S__lr",   # criterion 2
            "l4_probe_tab_L__lr", "l4_probe_L__lr"]
V1_ARMS = ["l2_tab__lr", "l3_tab_act__lr"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def locked_ok(lock: dict, f: Path) -> bool:
    """Resume: an output is reused only if it is in the lock and its sha256 still matches (every fit re-seeds, so
    skipping a completed fit cannot change any other fit)."""
    return f.name in lock and f.exists() and pv.sha256_file(f) == lock[f.name]


def main():
    if os.environ.get("TV1_REQUIRE_GPU") == "1":          # set by notebooks/07_colab_tv1.ipynb (addendum §3)
        import tensorflow as tf
        if not tf.config.list_physical_devices("GPU"):
            raise SystemExit("stop: TV1_REQUIRE_GPU=1 but TensorFlow sees no GPU (no CPU/GPU mixing)")
    PRED.mkdir(parents=True, exist_ok=True)
    cfg = load_config(V3 / "config_snapshot.yaml")
    seed0 = int(cfg["run"]["seed"])
    arms = {x.name: x for x in resolve_arms(cfg)}
    wk_h, wk_g = act.build_week_arrays(), T.week_arrays_2011()
    dev = T.load_dataset(OUT / "data" / "dev", wk_h)
    val = T.load_dataset(OUT / "data" / "val", wk_g)
    if not (val.labels.fillna(0) == 0).all().all():
        raise SystemExit("stop: validation labels are not masked")
    tasks = a.tasks.split(",")

    # ---------------- gate V1: combined pathway with UNharmonised development data reproduces stored v3 predictions
    frozen = build_dataset(cfg, log=lambda *x: None)
    dev_unh = T.load_dataset(OUT / "data" / "dev", wk_h)
    for c in ("comorbidity_count", "comorbidity_n_answered"):
        dev_unh.tab[c] = frozen.tab.loc[dev_unh.seqn, c].to_numpy()
    comb_unh, _ = T.combine(dev_unh, val)
    ctx_unh = Context(comb_unh, cfg, log=lambda *x: None)
    v1 = []
    for t in tasks:
        tv = TaskView(comb_unh, t, cfg["tasks"][t])
        z = np.load(V3 / "splits" / f"folds_{t}.npz")
        n_dev = int(np.isin(tv.seqn, dev.seqn).sum())
        if not (np.array_equal(z["seqn"], tv.seqn[:n_dev]) and np.array_equal(z["y"], tv.y[:n_dev])):
            raise SystemExit(f"GATE V1 FAILED: development task rows for {t} differ from the saved split")
        tr, te = split(z["folds"], 0, 0)
        for an in V1_ARMS:
            np.random.seed(seed0)
            p, _ = fit_predict(arms[an], tv, ctx_unh, tr, te, seed=seed0, repeat=0, fold=0)
            s = E.load_checked(V3, t, an)
            s = s[(s.repeat == 0) & (s.fold == 0)].set_index("seqn").reindex(tv.seqn[te])
            d = float(np.max(np.abs(s.p_cal.to_numpy() - p)))
            v1.append({"task": t, "arm": an, "max_abs_dp_cal": d, "ok": d <= 1e-9})
            log(f"V1 {t} {an}: max|dp| = {d:.2e}")
    pv.atomic_write_text(OUT / "audit" / f"v1_fit_reproduction{TAG}.csv", pd.DataFrame(v1).to_csv(index=False))
    if not all(r["ok"] for r in v1):
        raise SystemExit("GATE V1 FAILED")
    del comb_unh, ctx_unh, frozen, dev_unh

    # ---------------- main fits: full harmonised development -> validation
    comb, _ = T.combine(dev, val)
    ctx = Context(comb, cfg, embed_cache_dir=OUT / "cache" / "emb", log=lambda *x: None)
    lock = pv.read_json(PRED / "LOCK_main.json") if (PRED / "LOCK_main.json").exists() else {}
    info_p = OUT / "audit" / f"main_fit_info{TAG}.csv"
    sel = pd.read_csv(info_p).to_dict("records") if info_p.exists() else []
    for t in tasks:
        tv = TaskView(comb, t, cfg["tasks"][t])
        is_dev = np.isin(tv.seqn, dev.seqn)
        tr, te = np.flatnonzero(is_dev), np.flatnonzero(~is_dev)
        if not (np.all(np.diff(tr) > 0) and tr.max() < te.min()):
            raise SystemExit("stop: development rows are not first")
        for an in ARMS_NOW:
            if locked_ok(lock, PRED / f"main__{t}__{an}.parquet"):
                log(f"main {t} {an}: already locked, skipped")
                continue
            t0 = time.time()
            np.random.seed(seed0)
            p, info = fit_predict(arms[an], tv, ctx, tr, te, seed=seed0)
            df = pd.DataFrame({"task": t, "arm": an, "seqn": tv.seqn[te], "p_cal": p,
                               "p_raw": np.asarray(info.get("p_raw", np.full(len(te), np.nan)), float)})
            f = pv.atomic_write_parquet(PRED / f"main__{t}__{an}.parquet", df)
            lock[f.name] = pv.sha256_file(f)
            sel.append({"task": t, "arm": an, "n_dev": len(tr), "n_val": len(te), "selected_C": info.get("selected_C"),
                        "calibrator": str(info.get("calibrator")), "seconds": round(time.time() - t0, 1)})
            log(f"main {t} {an}: n_dev={len(tr)} n_val={len(te)} C={info.get('selected_C')} ({time.time()-t0:.0f}s)")
            pv.atomic_write_text(info_p, pd.DataFrame(sel).to_csv(index=False))
            pv.atomic_write_json(PRED / "LOCK_main.json", lock)

    if a.skip_subsamples:
        log("subsample refits skipped (provisional)")
        return

    # ---------------- criterion 2: 100 stratified 80% development subsamples, fixed feature matrices
    sub_lock = pv.read_json(PRED / "LOCK_sub.json") if (PRED / "LOCK_sub.json").exists() else {}
    for t in tasks:
        tv = TaskView(comb, t, cfg["tasks"][t])
        is_dev = np.isin(tv.seqn, dev.seqn)
        tr, te = np.flatnonzero(is_dev), np.flatnonzero(~is_dev)
        ydev = tv.y[tr]
        subs = []
        for b in range(a.n_sub):
            rng = np.random.default_rng(seed0 + 1000 + b)
            pick = np.concatenate([rng.choice(np.flatnonzero(ydev == k), size=int(round(0.8 * (ydev == k).sum())),
                                              replace=False) for k in (0, 1)])
            subs.append(np.sort(tr[pick]))
        for an in ARMS_SUB:
            if locked_ok(sub_lock, PRED / f"sub__{t}__{an}.npz"):
                log(f"sub {t} {an}: already locked, skipped")
                continue
            arm = arms[an]
            if arm.act == "pat_probe":                # embeddings fixed at the full-development scaler (plan §5)
                scope = make_scope(tv, tr, repeat=-1, fold=-1, stage="outer_fit", exclude_task_rows=te)
                sc = make_scope(tv, tr, repeat=-1, fold=-1, stage="outer_fit", parent=scope.digest)
                order = np.concatenate([tr, te])
                Eo = ctx.embedding_for(arm.pat_size, sc, tv.rows[order])
                Emb = np.empty_like(Eo)
                Emb[order] = Eo
                X_tab, cat, _ = tabular_part(arm, tv)
                F = Emb if X_tab is None else np.concatenate([X_tab, Emb], axis=1)
            else:
                F, cat = build_matrix(arm, tv, ctx)
            P = np.empty((a.n_sub, len(te)), np.float64)
            t0 = time.time()
            for b, trb in enumerate(subs):
                sb = seed0 + 1000 + b
                np.random.seed(sb)
                P[b] = fit_predict_tabular(arm.model, F[trb], tv.y[trb], F[te], cfg, cat, sb, info={},
                                           options=arm.options)
            f = PRED / f"sub__{t}__{an}.npz"
            pv.atomic_save_npz(f, p_cal=P, seqn=tv.seqn[te], sub_ids_digest=np.array([pv.ids_digest(tv.seqn[s]) for s in subs]))
            sub_lock[f.name] = pv.sha256_file(f)
            pv.atomic_write_json(PRED / "LOCK_sub.json", sub_lock)
            log(f"sub {t} {an}: {a.n_sub} refits ({time.time()-t0:.0f}s)")

    pv.atomic_write_json(OUT / "audit" / f"fit_provenance{TAG}.json", {
        "plan_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md"),
        "addendum_patl_sha256": pv.sha256_file(ROOT / "docs" / "TEMPORAL_VALIDATION_ADDENDUM_PATL_2026-12-21.md"),
        "code_sha256": {p: pv.sha256_file(ROOT / p) for p in ("pat_mm/temporal.py", "scripts/16_temporal_fit.py")},
        "tf_gpus": __import__("tensorflow").config.list_physical_devices("GPU").__repr__(),
        "seed": seed0, "n_sub": a.n_sub, "arms_main": ARMS_NOW, "arms_sub": ARMS_SUB,
        "embedding_stats": ctx.stats})
    log("done")


if __name__ == "__main__":
    main()
