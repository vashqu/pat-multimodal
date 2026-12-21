"""Report for a finished (or partial, visibly incomplete) run. Never fits a model on outer-test scores.

  --estimand mean-within-fold|equal-fold|pooled   --repeats common|all-light   --bagged (separate estimand)
  --n-boot N (10000 final; 500 smoke)  --strata (age/availability subgroups)  --survey (Rao-Wu weighted sensitivity)
  --out-dir DIR  write somewhere other than outputs/<run>/report (e.g. to regenerate a historical run's report
                 from its validated predictions without overwriting the original report); a provenance JSON is written.
Outputs: <out>/<table>__<estimand>__<repeats>__<probability>.csv (+ figures, summary markdown).
  addon_increments: registered Tier C add-on contrasts (arm_a = arm_b + blocks) within the observed-modality
  population, identical participants, documented component weight when available (with --strata / --survey).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pat_mm import report
from pat_mm.config import load_config
from pat_mm.paths import DATA_PROC, OUTPUTS
from pat_mm.provenance import atomic_write_text, read_json

ap = argparse.ArgumentParser()
ap.add_argument("--run-name", default="scientific_main_v2")
ap.add_argument("--n-boot", type=int, default=500)
ap.add_argument("--estimand", default="mean-within-fold", choices=["mean-within-fold", "equal-fold", "pooled"])
ap.add_argument("--repeats", default="common", choices=["common", "all-light"])
ap.add_argument("--probability", default="p_cal", choices=["p_cal", "p_raw"])
ap.add_argument("--strata", action="store_true")
ap.add_argument("--survey", action="store_true")
ap.add_argument("--bagged", action="store_true", help="repeat-bagged estimand table (separate, light arms only)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out-dir", default=None)
a = ap.parse_args()

run = OUTPUTS / a.run_name
cfg = load_config(run / "config_snapshot.yaml")
out = Path(a.out_dir) if a.out_dir else run / "report"
out.mkdir(parents=True, exist_ok=True)
tag = f"{'bagged' if a.bagged else a.estimand}__{a.repeats}__{a.probability}"
status = read_json(run / "run_status.json") if (run / "run_status.json").exists() else {"complete": False, "note": "no status"}
tasks = report.list_tasks(run)
ns = cfg["cv"]["n_splits"]
heavy = {x["name"] for x in cfg["arms"] if x.get("act") in ("pat_ft", "stack", "multimodal")}
written = []


def save(df, name):
    p = out / f"{name}__{tag}.csv"
    atomic_write_text(p, df.to_csv(index=False))
    written.append(p.name)
    return p


def arms_for(t):
    arms = report.list_arms(run, t)
    if a.repeats == "all-light" or a.bagged:
        arms = [x for x in arms if x not in heavy and not any(x.startswith(h + "__") for h in heavy)]
    return arms


est = "bagged" if a.bagged else a.estimand
rep = "common" if a.repeats == "common" else None
lad = pd.concat([report.ladder_table(run, [t], "l2_tab__lr", rep, a.n_boot, ns, arms_for(t), est, a.probability, a.seed)
                 for t in tasks], ignore_index=True)
lad.insert(0, "run_complete", status.get("complete"))
save(lad, "ladder")
if not a.bagged:
    lad_hgb = pd.concat([report.ladder_table(run, [t], "l2_tab__hgb", rep, a.n_boot, ns, arms_for(t), est, a.probability, a.seed)
                         for t in tasks], ignore_index=True)
    save(lad_hgb, "ladder_vs_l2hgb")
    if a.repeats == "common":
        con = report.contrast_table(run, cfg, a.n_boot, a.estimand, a.probability, "common", a.seed, ns)
        save(con, "contrasts")
    cal = report.calibration_table(run, tasks, ns, a.probability, a.repeats)
    save(cal, "calibration_bins")
tsz = report.training_size_table(run)
if len(tsz):
    save(tsz, "training_sizes")
lc = report.learning_curves(run)
if len(lc):
    save(lc, "learning_curves")
ts = report.timing_summary(run)
if len(ts):
    save(ts.reset_index(), "resources")

ds = None
if a.strata or a.survey:
    from pat_mm.data.dataset import build_dataset
    ds = build_dataset(cfg, log=lambda *x: None)
    if cfg["run"].get("subsample"):
        ds = ds.subsample(int(cfg["run"]["subsample"]), cfg["run"]["seed"])
pairs = []
for pr in report.registry_pairs(cfg, run, tasks):        # every registered contrast incl. exploratory (Tier C, controls)
    if pr["arm_a"] in report.list_arms(run, pr["task"]) and pr["arm_b"] in report.list_arms(run, pr["task"]):
        pairs.append((pr["task"], pr["arm_a"], pr["arm_b"]))
for t in tasks:
    if "l2_tab__hgb" in report.list_arms(run, t) and "l0_demo__hgb" in report.list_arms(run, t):
        pairs.append((t, "l2_tab__hgb", "l0_demo__hgb"))
    for x in report.list_arms(run, t):
        if "__ttrm_" in x:
            pairs.append((t, x, x.split("__ttrm_")[0]))          # test-time module removal (reliance, not training value)
pairs = list(dict.fromkeys(pairs))
if a.strata and not a.bagged:
    save(report.subgroup_table(run, ds, cfg, pairs, a.n_boot, ns, a.probability, a.seed), "subgroups")
design = pd.read_parquet(DATA_PROC / "dataset" / "survey_design_full.parquet") if a.survey else None
if a.survey and not a.bagged:
    save(report.survey_table(run, ds, cfg, pairs, a.n_boot, ns, a.seed, design), "survey")
if (a.strata or a.survey) and not a.bagged:
    save(report.addon_increment_table(run, ds, cfg, a.n_boot, ns, a.probability, a.seed, design, tasks=tasks), "addon_increments")

# ---------------- figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not a.bagged and len(cal):
        for t in tasks:
            sub = cal[(cal.task == t) & (cal.probability == a.probability)]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(5.2, 5))
            for arm, g in sub.groupby("arm"):
                if "__ttrm_" in arm:
                    continue
                ax.plot(g.bin_mean_p, g.bin_observed_rate, marker="o", ms=3, lw=1, label=arm)
            m = float(np.nanmax(sub[["bin_mean_p", "bin_observed_rate"]].to_numpy())) if len(sub) else 1
            ax.plot([0, m], [0, m], color="grey", lw=1, ls="--")
            ax.set_xlabel("mean predicted risk (bin)"); ax.set_ylabel("observed rate (bin)")
            ax.set_title(f"{t}: reliability ({a.probability})", loc="left", fontsize=10)
            ax.legend(fontsize=6, ncol=1, frameon=False)
            fig.tight_layout(); fig.savefig(out / f"calibration_{t}__{tag}.png", dpi=120); plt.close(fig)
    if len(lc):
        for (t, arm), g in lc.groupby(["task", "arm"]):
            fig, ax = plt.subplots(figsize=(6, 3.4))
            for (job, phase), h in g.groupby(["job", "phase"]):
                if "val_loss" in h and h.val_loss.notna().any():
                    ax.plot(h.epoch, h.val_loss, lw=1, label=f"{job} {phase} val")
                if "train_loss" in h and h.train_loss.notna().any():
                    ax.plot(h.epoch, h.train_loss, lw=1, ls=":", label=f"{job} {phase} train")
            ax.set_xlabel("epoch"); ax.set_ylabel("log loss"); ax.set_title(f"{t} / {arm}", loc="left", fontsize=9)
            ax.legend(fontsize=5, frameon=False)
            fig.tight_layout(); fig.savefig(out / f"learning_{t}__{arm}.png", dpi=110); plt.close(fig)
except Exception as e:  # figures are convenience only
    print("figure generation failed:", repr(e))

summary = [f"# Report {a.run_name} ({tag})", "",
           f"Run complete: **{status.get('complete')}** (remaining jobs: {status.get('remaining')}). "
           "Incomplete runs are NOT comparable ladders.", "",
           "Inference: participant bootstrap CIs are conditional on fixed cross-fitted scores (training variability "
           "excluded); `tail_compatibility` is descriptive; `p_centered_approx` is an approximate conditional test; Holm "
           "applies only to the primary family. Training/split uncertainty: corrected repeated-CV t columns (cvt_*).", "",
           "Files: " + ", ".join(written)]
atomic_write_text(out / f"README__{tag}.md", "\n".join(summary) + "\n")
from pat_mm import provenance as _pv
from pat_mm.paths import ROOT as _ROOT
_pv.atomic_write_json(out / f"provenance__{tag}.json", {
    "source_run": str(run), "source_manifest_sha256": _pv.sha256_file(run / "manifest.json") if (run / "manifest.json").exists() else None,
    "predictions_reused": True, "models_refit": False, "args": vars(a), "written": written,
    "report_code_sha256": {f: _pv.sha256_file(_ROOT / f) for f in ("pat_mm/report.py", "pat_mm/metrics.py", "scripts/04_make_report.py")}})
print("\n".join(summary))
if not a.bagged and a.repeats == "common":
    pd.set_option("display.width", 220)
    cols = [c for c in ["family", "task", "contrast", "arm_a", "arm_b", "n", "events", "auroc_a", "auroc_b", "d_auroc",
                        "d_auroc_lo", "d_auroc_hi", "p_centered_approx", "p_holm_primary", "cvt_lo", "cvt_hi", "status"] if c in con]
    print(con[cols].round(4).to_string(index=False))
