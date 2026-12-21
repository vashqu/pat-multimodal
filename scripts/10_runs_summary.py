"""Persistent handoff for a (possibly still running / partial) benchmark run: outputs/<run>/RUNS_SUMMARY.md.

Read-only with respect to predictions, checkpoints and the manifest. Job status is recomputed from the run's own
config snapshot with the runner's validation (`job_is_complete`: prediction + validated sidecar + manifest digest).
Result tables are taken from the run's report directory; anything computed with < 10,000 bootstrap replicates or
from an incomplete run is labelled PROVISIONAL.
  .venv/bin/python scripts/10_runs_summary.py --run-name scientific_main_v3 [--pid-file outputs/<run>/run.pid]
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pat_mm import provenance as pv
from pat_mm import report
from pat_mm.config import load_config
from pat_mm.paths import OUTPUTS

ap = argparse.ArgumentParser()
ap.add_argument("--run-name", required=True)
ap.add_argument("--pid-file", default=None)
ap.add_argument("--resume-cmd", default=None)
ap.add_argument("--n-boot-final", type=int, default=10000)
a = ap.parse_args()

run = OUTPUTS / a.run_name
cfg = load_config(run / "config_snapshot.yaml")
status = pv.read_json(run / "run_status.json") if (run / "run_status.json").exists() else {}
L = []
w = L.append


def fmt(x, nd=3):
    try:
        return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def md(df: pd.DataFrame, cols=None, nd=3, max_rows=60) -> str:
    if df is None or len(df) == 0:
        return "_(none)_\n"
    d = df[[c for c in (cols or df.columns) if c in df.columns]].head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: fmt(v, nd))
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in d.itertuples(index=False))
    more = f"\n_({len(df) - max_rows} more rows in the CSV)_\n" if len(df) > max_rows else ""
    return head + body + more


# ------------------------------------------------------------------ process / stop reason
pid, alive = None, False
pid_file = Path(a.pid_file) if a.pid_file else run / "run.pid"
if pid_file.exists():
    try:
        pid = int(pid_file.read_text().split()[0])
        os.kill(pid, 0)
        alive = True
    except (ValueError, ProcessLookupError, PermissionError, IndexError):
        alive = False
    ex = run / "train_exit_code.txt"           # wrapper alive but training finished (reporting phase)
    if alive and ex.exists() and ex.stat().st_mtime >= pid_file.stat().st_mtime:
        alive = False
jobs_log = report.read_jsonl(run / "logs" / "jobs.jsonl")
fails = report.read_jsonl(run / "logs" / "failures.jsonl")
last_job_t = (run / "logs" / "jobs.jsonl").stat().st_mtime if (run / "logs" / "jobs.jsonl").exists() else None
st_t = (run / "run_status.json").stat().st_mtime if (run / "run_status.json").exists() else None
if alive:
    stop = "STILL RUNNING (process alive) - nothing below is final"
elif status.get("complete"):
    stop = "COMPLETE: every planned job has a validated prediction"
elif status.get("budget_stop") and st_t and (last_job_t is None or st_t >= last_job_t):
    stop = "STOPPED: time budget reached (resume with the same command)"
elif st_t and last_job_t and st_t >= last_job_t:
    stop = "STOPPED: session ended with jobs remaining (see failures / remaining)"
else:
    stop = "STOPPED WITHOUT FINAL STATUS: process not alive and run_status.json older than the last job (crash/kill?)"

# ------------------------------------------------------------------ planned / complete / failed / remaining
plan_rows = []
try:
    from pat_mm.arms import resolve_arms
    from pat_mm.cv import make_folds, split
    from pat_mm.data.dataset import TaskView, build_dataset
    from pat_mm.runner import job_is_complete, plan_jobs
    ds = build_dataset(cfg, log=lambda *x: None)
    if cfg["run"].get("subsample"):
        ds = ds.subsample(int(cfg["run"]["subsample"]), cfg["run"]["seed"])
    tvs = {n: TaskView(ds, n, t) for n, t in cfg["tasks"].items()}
    folds = {n: make_folds(tv.y, cfg["cv"]["n_splits"], max(cfg["cv"]["repeats_light"], cfg["cv"]["repeats_heavy"]),
                           cfg["run"]["seed"], cfg["cv"]["stratify"]) for n, tv in tvs.items()}
    mdig = status.get("manifest_digest") or pv.digest(pv.read_json(run / "manifest.json"))
    failed_labels = set(fails.job) if len(fails) else set()
    for j in plan_jobs(cfg, tvs, resolve_arms(cfg), lambda *x: None):
        ok, why = job_is_complete(j, run, tvs[j.task], split(folds[j.task], j.repeat, j.fold)[1], mdig)
        lab = f"{j.task}/{j.arm.name}/r{j.repeat}f{j.fold}"
        plan_rows.append({"task": j.task, "family": j.group, "arm": j.arm.name, "state":
                          "complete" if ok else ("failed" if lab in failed_labels else "remaining")})
    plan_err = None
except Exception as e:  # never let the handoff fail because of the plan reconstruction
    plan_err = repr(e)
plan = pd.DataFrame(plan_rows)

# ------------------------------------------------------------------ header
w(f"# RUNS_SUMMARY - {a.run_name}\n")
w(f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by scripts/10_runs_summary.py (regenerate any time)._\n")
w(f"**Execution state:** {stop}.  ")
w(f"**Configuration:** `{run / 'config_snapshot.yaml'}` (experiment.yaml; subsample = {cfg['run'].get('subsample')}, "
  f"{cfg['cv']['n_splits']} folds, {cfg['cv']['repeats_light']} light / {cfg['cv']['repeats_heavy']} heavy repeats).  ")
if pid:
    w(f"**PID:** {pid} ({'alive' if alive else 'not running'}).  ")
w(f"**run_status.json:** `{json.dumps(status)}`\n")
final_ok = status.get("complete") and not alive
w("> " + ("All planned jobs are complete; results below are final for this configuration if the report used "
          f"{a.n_boot_final:,} bootstrap replicates." if final_ok else
          "**PROVISIONAL / PARTIAL RUN.** Results are restricted to complete, properly paired folds/repeats; contrasts whose "
          "arms are not yet complete are listed as missing. Nothing here is a finished comparison unless marked complete.") + "\n")

w("## Jobs by task and model family\n")
if plan_err:
    w(f"Plan reconstruction failed: `{plan_err}`\n")
elif len(plan):
    t = plan.pivot_table(index=["family"], columns="state", values="arm", aggfunc="size", fill_value=0)
    for c in ("complete", "failed", "remaining"):
        if c not in t:
            t[c] = 0
    t["planned"] = t[["complete", "failed", "remaining"]].sum(axis=1)
    order = [g["group"] for g in cfg.get("schedule", [])] + ["other"]
    t = t.reindex([g for g in order if g in t.index] + [g for g in t.index if g not in order])
    w(md(t.reset_index()[["family", "planned", "complete", "failed", "remaining"]]))
    w("\nBy task:\n")
    tt = plan.pivot_table(index="task", columns="state", values="arm", aggfunc="size", fill_value=0).reset_index()
    w(md(tt))
    w(f"\nTotal planned {len(plan):,}; complete {int((plan.state == 'complete').sum()):,}; "
      f"failed (unresolved) {int((plan.state == 'failed').sum()):,}; remaining {int((plan.state == 'remaining').sum()):,}.\n")
if len(fails):
    w("\nFailures logged (latest per job):\n")
    w(md(fails.drop_duplicates("job", keep="last")[["job", "error"]].assign(error=lambda d: d.error.str[:160]), max_rows=30))

# ------------------------------------------------------------------ runtime / resources
w("\n## Runtime, memory, swap, throughput\n")
if len(jobs_log):
    jl = jobs_log.copy()
    for c in ("res_seconds", "res_peak_tree_rss_mb", "res_min_sys_avail_gb", "res_swap_growth_gb", "res_peak_swap_gb"):
        jl[c] = pd.to_numeric(jl.get(c), errors="coerce")
    tot_h = jl.res_seconds.sum() / 3600
    first = (run / "logs" / "runner.log").stat().st_ctime if (run / "logs" / "runner.log").exists() else None
    w(f"Jobs logged: {len(jl):,}; summed fit time {tot_h:.2f} h; peak process-tree RSS {fmt(jl.res_peak_tree_rss_mb.max() / 1000, 2)} GB; "
      f"minimum available RAM {fmt(jl.res_min_sys_avail_gb.min(), 2)} GB; maximum per-job swap growth "
      f"{fmt(jl.res_swap_growth_gb.max(), 2)} GB; peak swap used {fmt(jl.res_peak_swap_gb.max(), 2)} GB "
      "(NA = telemetry unavailable, never imputed).\n")
    g = jl.groupby("group").agg(jobs=("arm", "size"), sec_mean=("res_seconds", "mean"), hours=("res_seconds", lambda s: s.sum() / 3600),
                                peak_rss_gb=("res_peak_tree_rss_mb", lambda s: s.max() / 1000)).reset_index()
    g["jobs_per_hour"] = g.jobs / g.hours.replace(0, np.nan)
    w(md(g, nd=2))
else:
    w("_No completed jobs logged yet._\n")

# ------------------------------------------------------------------ learning curves
w("\n## Training / inner-validation learning curves\n")
try:
    lc = report.learning_curves(run)
except Exception as e:
    lc = pd.DataFrame(); w(f"learning-curve extraction failed: `{e!r}`\n")
if len(lc) and "val_loss" in lc:
    rows = []
    for (task, arm, phase), d in lc.groupby(["task", "arm", "phase"]):
        per_job = d.groupby("job").agg(epochs=("epoch", "max"), best=("val_loss", "idxmin"))
        best_ep = d.loc[per_job.best.dropna().astype(int), "epoch"] if per_job.best.notna().any() else pd.Series(dtype=float)
        first = d.sort_values("epoch").groupby("job").val_loss.first()
        bestv = d.groupby("job").val_loss.min()
        rows.append({"task": task, "arm": arm, "phase": phase, "fits": len(per_job), "median_epochs": per_job.epochs.median(),
                     "median_best_epoch": best_ep.median() if len(best_ep) else np.nan,
                     "share_best_at_last_epoch": float(np.mean(best_ep.to_numpy() == per_job.epochs.reindex(per_job.index).to_numpy()[:len(best_ep)])) if len(best_ep) else np.nan,
                     "median_val_loss_first": first.median(), "median_val_loss_best": bestv.median()})
    lcs = pd.DataFrame(rows)
    w(md(lcs, nd=4))
    w("\nReading: `share_best_at_last_epoch` near 1 suggests training stopped before validation loss stopped improving "
      "(schedule may be short); best epoch 1 with flat validation loss suggests little learning beyond the head/prior.\n")
else:
    w("_No neural-network histories yet (light arms have none)._\n")
tsz = report.training_size_table(run)
if len(tsz):
    w("\nFit / validation sizes of no-refit protocols (L7 and its matched baseline):\n")
    w(md(tsz.groupby(["task", "arm"]).agg(jobs=("job", "size"), n_outer_train=("n_outer_train", "median"), n_fit=("n_fit", "median"),
                                          n_val=("n_val", "median"), val_events=("val_events", "median"),
                                          unstable=("unstable_selection", "sum")).reset_index(), nd=0))

# ------------------------------------------------------------------ results
rd = run / "report"


def latest(pattern):
    fs = sorted(glob.glob(str(rd / pattern)), key=os.path.getmtime)
    return Path(fs[-1]) if fs else None


prov = latest("provenance__mean-within-fold__common__p_cal.json")
nb = pv.read_json(prov)["args"]["n_boot"] if prov else None
label = ("FINAL" if (final_ok and nb and nb >= a.n_boot_final) else
         f"PROVISIONAL ({'run incomplete' if not final_ok else ''}{'; ' if not final_ok and nb and nb < a.n_boot_final else ''}"
         f"{f'{nb} bootstrap replicates' if nb and nb < a.n_boot_final else ''})")
w(f"\n## Results ({label})\n")
if (rd / "REPORT_ERRORS.log").exists():
    w(f"**Reporting errors were recorded** (training results untouched): `{rd / 'REPORT_ERRORS.log'}`\n")
w("Primary estimand: mean-within-fold AUROC (pair-weighted within folds, averaged over common complete repeats). "
  "Intervals: conditional participant bootstrap (fixed cross-fitted scores; training variability excluded); "
  "`cvt_*` columns add a corrected repeated-CV t sensitivity for split/training variability.\n")


def verdict(r):
    lo, hi = r.get("d_auroc_lo"), r.get("d_auroc_hi")
    if r.get("status") != "ok" or lo is None or hi is None or not np.isfinite(lo) or not np.isfinite(hi):
        return "not estimable (missing / incomplete)"
    if lo > 0:
        return "evidence of improvement (CI > 0)"
    if hi < 0:
        return "no demonstrated improvement (CI < 0: worse)"
    return "uncertain (CI includes 0): no demonstrated improvement"


con_p = latest("contrasts__mean-within-fold__common__p_cal.csv")
if con_p:
    con = pd.read_csv(con_p)
    con["verdict"] = [verdict(r) for r in con.to_dict("records")]
    w(f"### Registered incremental contrasts (`{con_p.name}`)\n")
    w("Primary family = registry C1-C5 on depression (Holm over the primary family); others secondary/exploratory, unadjusted.\n\n")
    w(md(con, ["family", "task", "contrast", "arm_a", "arm_b", "n", "events", "auroc_a", "auroc_b", "d_auroc", "d_auroc_lo",
               "d_auroc_hi", "p_holm_primary", "cvt_lo", "cvt_hi", "cvt_status", "d_brier", "verdict", "status"], max_rows=80))
else:
    w("_No contrast table yet (report not run, or failed)._\n")
lad_p = latest("ladder__mean-within-fold__common__p_cal.csv")
if lad_p:
    lad = pd.read_csv(lad_p)
    w(f"\n### Ladder vs L2 LR with calibration (`{lad_p.name}`)\n")
    w(md(lad, ["task", "arm", "n", "events", "n_repeats", "auroc", "auroc_lo", "auroc_hi", "d_auroc_vs_ref", "d_lo", "d_hi",
               "brier", "calibration_intercept", "calibration_slope", "mean_prediction", "prevalence"], max_rows=80))
for name, title in (("addon_increments", "Tier C add-on increments within the observed-modality population"),
                    ("subgroups", "Subgroups (age / availability strata)"), ("survey", "Survey-weighted sensitivity (Rao-Wu)")):
    p = latest(f"{name}__mean-within-fold__common__p_cal.csv")
    w(f"\n### {title}\n")
    if p:
        d = pd.read_csv(p)
        w(f"`{p}`: {len(d)} rows; statuses: {d.status.value_counts().to_dict() if 'status' in d else 'n/a'}.\n")
        if name == "addon_increments":
            w(md(d, ["task", "arm_a", "arm_b", "population", "n", "events", "d_auroc", "d_lo", "d_hi", "weight", "weighted_status",
                     "d_auroc_w", "d_lo_w", "d_hi_w", "status"], max_rows=40))
    else:
        w("_not available yet_\n")

w("\n## Limitations\n")
w("- Cross-sectional prediction, not causation; survey-weighted results are conditional on the analysed cohort.\n"
  "- Bootstrap CIs are conditional on fixed scores; heavy arms (L5/L6/L7) have one repeat, so split/training variability "
  "is only partly reflected (see cvt_* columns).\n"
  "- Partial runs: arms later in the schedule (L5/L6/L7, PAT-M/L) may be absent; their contrasts are listed as missing, "
  "not as null results.\n"
  "- PhysioNet minute QC under-reports some CDC-flagged minutes (SPEC_DEVIATIONS D2); main-bout sleep features bridge "
  "PAXPREDM-4 (undetermined) minutes as an explicit assumption with a strict sensitivity arm (D1).\n"
  "- L7 uses a no-refit protocol (fit on ~80% of the outer-training fold); `l2_tab_l7size__hgb` is the matched-size "
  "sensitivity. The PAT-L 150-epoch tutorial reproduction is GPU-only and not part of this run.\n")
resume = a.resume_cmd or (f"cd {Path.cwd()} && caffeinate -dimsu .venv/bin/python scripts/03_run_experiments.py --config "
                          f"experiment.yaml --run-name {a.run_name} --max-hours 10")
w(f"\n## Resume\n\n```bash\n{resume}\n```\n(or `scripts/overnight_run.sh {a.run_name} <hours>` for run + report + summary). "
  "Completed jobs are skipped (validated sidecars); a changed science config/code is rejected before any write.\n")
pv.atomic_write_text(run / "RUNS_SUMMARY.md", "".join(x if x.endswith("\n") else x + "\n" for x in L))
print(f"wrote {run / 'RUNS_SUMMARY.md'} | state: {stop}")
