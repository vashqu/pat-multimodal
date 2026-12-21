"""Inner-only L5 training diagnostics (WP5). NEVER reads the outer test fold.

For one development outer-training fold: >= 3 prespecified seeds, each with its own inner split and inner-only
scaler; compares (a) frozen encoder + linear head, (b) staged fine-tune at each encoder LR, (c) the original
tutorial-like recipe (MLP head, everything trainable from step 0, balanced class weights, early stopping on val AUC).
Reports inner-validation log loss / exact AUROC, prediction spread, selected epochs and full learning curves.

  .venv/bin/python scripts/08_l5_diagnostics.py --task depression --fold 0 --seeds 0 1 2 [--subsample 1200]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pat_mm import provenance as pv
from pat_mm.arms import Context, make_scope
from pat_mm.config import load_config
from pat_mm.cv import make_folds, split
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.models import pat_keras as pk
from pat_mm.paths import OUTPUTS
from pat_mm.utils.resources import ResourceMonitor

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="experiment.yaml")
ap.add_argument("--task", default="depression")
ap.add_argument("--size", default="S")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--subsample", type=int, default=None)
ap.add_argument("--tutorial-epochs", type=int, default=None)
a = ap.parse_args()

cfg = load_config(a.config)
ds = build_dataset(cfg, log=lambda *x: None)
if a.subsample:
    ds = ds.subsample(a.subsample, cfg["run"]["seed"])
tv = TaskView(ds, a.task, cfg["tasks"][a.task])
folds = make_folds(tv.y, cfg["cv"]["n_splits"], 1, cfg["run"]["seed"], cfg["cv"]["stratify"])
tr, te = split(folds, 0, a.fold)                     # te is never used below
ctx = Context(ds, cfg)
pc, ft = cfg["pat"], cfg["pat"]["finetune"]
out_dir = OUTPUTS / "diagnostics" / f"l5_{a.task}_{a.size}_fold{a.fold}{'_sub' + str(a.subsample) if a.subsample else ''}"
out_dir.mkdir(parents=True, exist_ok=True)
rows, curves = [], []
with ResourceMonitor(out_dir / "resource.csv", interval=2) as mon:
    for seed in a.seeds:
        itr, iva = train_test_split(np.arange(len(tr)), test_size=ft["val_fraction"], stratify=tv.y[tr], random_state=seed)
        fit, val = tr[itr], tr[iva]
        sc = make_scope(tv, fit, stage="inner_fit", exclude_task_rows=np.concatenate([val, te]))
        Xf, Xv = ctx.scaled_for(sc, tv.rows[fit]), ctx.scaled_for(sc, tv.rows[val])
        with mon.span(f"staged_seed{seed}") as st:
            sel = pk.select_l5_schedule(Xf, tv.y[fit], Xv, tv.y[val], a.size, ft, seed, pc["weight_set"], pc["input_size"])
        for c in sel["candidates"]:
            rows.append({"seed": seed, "recipe": c["strategy"], "val_log_loss": c["val_loss"], "val_auroc": c["val_auc"],
                         "head_epochs": c["head_epochs"], "ft_epochs": c["ft_epochs"], "selected": c["strategy"] == sel["selected"]["strategy"],
                         "val_events": sel["val_events"], "fit_events": sel["fit_events"], "seconds_all_candidates": st.seconds,
                         "peak_rss_mb": st.peak_tree_rss_mb, "encoder_change": c.get("encoder_max_abs_change")})
        for name, hist in sel["histories"].items():
            curves += [{"seed": seed, "recipe": name, **h} for h in hist]
        tut = {"head": "mlp", "lr": 1e-5, "batch_size": ft["batch_size"], "max_epochs": a.tutorial_epochs or ft["ft_stage"]["max_epochs"],
               "early_stop_patience": ft["ft_stage"]["patience"], "val_fraction": ft["val_fraction"], "class_weight": "balanced"}
        with mon.span(f"tutorial_seed{seed}") as st:
            p, info = pk.finetune_predict(Xf, tv.y[fit], Xv, a.size, tut, seed=seed, weight_set=pc["weight_set"], input_size=pc["input_size"])
        yv = tv.y[val]
        rows.append({"seed": seed, "recipe": "tutorial_like_balanced_mlp", "val_log_loss": pk._bce_logits(yv, np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))),
                     "val_auroc": pk._auc(yv, p), "head_epochs": None, "ft_epochs": info["epochs_run"], "selected": False,
                     "val_events": int(yv.sum()), "fit_events": int(tv.y[fit].sum()), "seconds_all_candidates": st.seconds,
                     "peak_rss_mb": st.peak_tree_rss_mb, "mean_pred": float(np.mean(p)), "pred_sd": float(np.std(p))})
        curves += [{"seed": seed, "recipe": "tutorial_like_balanced_mlp", "epoch": e + 1, "val_auc_keras": v}
                   for e, v in enumerate(info["history_val_auc"])]
df = pd.DataFrame(rows)
pv.atomic_write_text(out_dir / "summary.csv", df.to_csv(index=False))
pv.atomic_write_text(out_dir / "curves.csv", pd.DataFrame(curves).to_csv(index=False))
pv.atomic_write_json(out_dir / "meta.json", {"task": a.task, "size": a.size, "fold": a.fold, "seeds": a.seeds,
                                             "outer_train_ids_digest": pv.ids_digest(tv.seqn[tr]), "n_outer_train": int(len(tr)),
                                             "note": "inner-only; outer test fold never read; seeds prespecified, never selected by test AUROC"})
print(df.round(4).to_string(index=False))
print("->", out_dir)
