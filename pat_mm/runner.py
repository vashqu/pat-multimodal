"""Resumable experiment runner with an immutable scientific manifest, validated job completion and resource logs.

Layout of a run (outputs/<run>/):
  manifest.json            immutable scientific manifest (written once; resume must match EXACTLY or ValueError)
  env.json  config_snapshot.yaml
  splits/folds_<task>.npz  splits/split_manifest.json   (participant ids, labels, fold ids per repeat)
  preds/<task>/<arm>/r{r}_f{f}.parquet      task, arm, repeat, fold, seqn, y, p_raw, p_cal, scope_digest
  preds/<task>/<arm>/r{r}_f{f}.done.json    completion sidecar: parquet sha256, test ids/labels digests, manifest
  logs/fits/<task>/<arm>/r{r}_f{f}.json      selected hyperparameters, inner ids digests, histories, calibrators
  logs/resource.csv  logs/jobs.jsonl  logs/failures.jsonl  logs/runner.log  run_status.json
  cache/emb/  checkpoints/  quarantine/
A job is complete only if its sidecar exists AND the parquet checksum, exact test ids, labels, row count and
manifest digest all verify. Anything else is re-run (corrupt files are moved to quarantine/, never deleted).
Changing the science (dataset, labels, features, splits, arms/hyperparameters, weights, schema/code versions,
numerical environment) requires a new run name. run.name / max_hours / resource_interval_s / min_avail_gb may change.
"""
from __future__ import annotations

import json
import platform
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import arms as arms_mod
from . import provenance as pv
from .arms import ArmSpec, Context, resolve_arms
from .config import load_config
from .cv import make_folds, split
from .data.dataset import Dataset, TaskView, build_dataset
from .metrics import auroc
from .paths import OUTPUTS, ROOT
from .utils.logging import get_logger
from .utils.resources import ResourceMonitor
from .utils.seed import set_seed
from .utils.timing import StageTimer, fmt_seconds

NON_SCIENCE_RUN_KEYS = ("name", "max_hours", "resource_interval_s", "min_avail_gb", "log_every")
SCIENCE_CODE = ["pat_mm/arms.py", "pat_mm/cv.py", "pat_mm/provenance.py", "pat_mm/runner.py"]
SCIENCE_CODE_GLOBS = ["pat_mm/models/*.py", "pat_mm/data/*.py"]
PRED_COLS = ["task", "arm", "repeat", "fold", "seqn", "y", "p_raw", "p_cal", "scope_digest"]


@dataclass
class Job:
    task: str
    arm: ArmSpec
    repeat: int
    fold: int
    group: str

    def stem(self) -> str:
        return f"r{self.repeat}_f{self.fold}"

    def path(self, run_dir: Path, arm_name: str | None = None) -> Path:
        return run_dir / "preds" / self.task / (arm_name or self.arm.name) / f"{self.stem()}.parquet"

    def sidecar(self, run_dir: Path, arm_name: str | None = None) -> Path:
        return self.path(run_dir, arm_name).with_suffix(".done.json")


def env_info() -> dict:
    import numpy, pandas, sklearn
    info = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system(),
            "sklearn": sklearn.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__}
    try:
        import keras
        import tensorflow as tf
        info.update(tensorflow=tf.__version__, keras=keras.__version__)
    except Exception:
        pass
    return info


def host_info() -> dict:
    info = {"platform": platform.platform()}
    try:
        import psutil
        info.update(cpu_count=psutil.cpu_count(), ram_gb=round(psutil.virtual_memory().total / 1e9, 1))
    except Exception as e:
        info["psutil"] = repr(e)
    return info


def science_config(cfg: dict) -> dict:
    out = json.loads(json.dumps(cfg, default=str))
    for k in NON_SCIENCE_RUN_KEYS:
        out.get("run", {}).pop(k, None)
    return out


def code_digest() -> dict:
    files = [ROOT / p for p in SCIENCE_CODE]
    for g in SCIENCE_CODE_GLOBS:
        files += sorted(ROOT.glob(g))
    return {str(p.relative_to(ROOT)): pv.sha256_file(p) for p in files if p.exists()}


def weights_digests(cfg: dict, arms: list[ArmSpec]) -> dict:
    from .models.pat_keras import weights_digest
    sizes = {a.pat_size for a in arms if a.pat_size} | ({cfg.get("multimodal", {}).get("pat_size", "S")}
                                                        if any(a.act == "multimodal" for a in arms) else set())
    sizes |= {b.pat_size for a in arms if a.act == "stack" for b in resolve_arms(cfg, True) if b.name in a.bases and b.pat_size}
    return {s: weights_digest(s, cfg["pat"]["weight_set"]) for s in sorted(sizes)}


def make_manifest(cfg: dict, ds: Dataset, task_views: dict, folds: dict, arms: list[ArmSpec]) -> dict:
    return {"science_config": science_config(cfg),
            "dataset": {"content_digest": ds.content_digest(), "ids_digest": pv.ids_digest(ds.seqn), "n": len(ds),
                        "build_key": (ds.provenance or {}).get("key"), "cohort_rule": ds.cohort_rule},
            "features": {"blocks": ds.blocks, "kinds": ds.kinds, "sources": ds.sources},
            "tasks": {n: {"ids_digest": pv.ids_digest(tv.seqn), "labels_digest": pv.sha256_array(tv.y.astype(np.int8)),
                          "n": len(tv), "events": int(tv.y.sum())} for n, tv in task_views.items()},
            "splits": {n: pv.sha256_array(f) for n, f in folds.items()},
            "arms": [a.spec_dict() for a in arms], "weights_sha256": weights_digests(cfg, arms),
            "schemas": pv.SCHEMA_VERSIONS, "code_sha256": code_digest(), "numerical_env": env_info()}


def plan_jobs(cfg: dict, task_views: dict[str, TaskView], arms: list[ArmSpec], log=print,
              tasks: list[str] | None = None, arm_names: list[str] | None = None) -> list[Job]:
    cv = cfg["cv"]
    sched = cfg.get("schedule") or [{"group": "all", "arms_matching": [""]}]
    jobs: list[Job] = []
    claimed: set[str] = set()
    groups = list(sched) + [{"group": "other", "arms_matching": [""]}]
    for g in groups:
        order = g.get("task_order") or list(task_views)
        order = order + [t for t in task_views if t not in order]
        for tname in order:
            if tname not in task_views or (tasks and tname not in tasks):
                continue
            if g.get("tasks") and tname not in g["tasks"]:
                continue
            tv = task_views[tname]
            for arm in arms:
                key = f"{tname}|{arm.name}"
                if key in claimed or (arm_names and arm.name not in arm_names) or (arm.tasks and tname not in arm.tasks):
                    continue
                if not any(arm.name.startswith(p) for p in g["arms_matching"]):
                    continue
                claimed.add(key)
                bad = tv.violations(arm.blocks, arm.overlap)
                if arm.act == "stack":
                    by = {a.name: a for a in resolve_arms(cfg, True)}
                    for b in arm.bases:
                        bad += [f"base {b}: {v}" for v in tv.violations(by[b].blocks, by[b].overlap)]
                if bad:
                    log(f"  skip {tname}/{arm.name}: {'; '.join(bad)}")
                    continue
                reps = cv["repeats_heavy"] if arm.heavy else cv["repeats_light"]
                for r in range(reps):
                    for f in range(cv["n_splits"]):
                        jobs.append(Job(tname, arm, r, f, g["group"]))
    return jobs


# ------------------------------------------------------------------ run-dir state
def _check_or_write_manifest(run_dir: Path, manifest: dict, log) -> None:
    p = run_dir / "manifest.json"
    if p.exists():
        old = pv.read_json(p)
        new = pv.jsonable(manifest)
        if old != new:
            diffs = pv.diff_dicts(old, new)
            raise ValueError(f"run '{run_dir.name}' was created with different science; use a new run name. "
                             f"{len(diffs)} difference(s): " + " | ".join(diffs[:12]))
        log("manifest verified: resuming with identical science")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        pv.atomic_write_json(p, manifest)


def _split_manifest(task_views, folds) -> dict:
    out = {}
    for n, tv in task_views.items():
        f = folds[n]
        out[n] = {"n": len(tv), "events": int(tv.y.sum()), "ids_digest": pv.ids_digest(tv.seqn),
                  "folds": [[{"fold": int(k), "n_test": int((f[r] == k).sum()), "events_test": int(tv.y[f[r] == k].sum()),
                              "test_ids_digest": pv.ids_digest(tv.seqn[f[r] == k])} for k in np.unique(f[r])]
                            for r in range(len(f))]}
    return out


def _persist_splits(run_dir: Path, task_views, folds) -> None:
    sd = run_dir / "splits"
    man = _split_manifest(task_views, folds)
    mp = sd / "split_manifest.json"
    if mp.exists():
        if pv.read_json(mp) != pv.jsonable(man):
            raise ValueError("saved split manifest differs from recomputed folds")
        return
    for n, tv in task_views.items():
        pv.atomic_save_npz(sd / f"folds_{n}.npz", folds=folds[n], seqn=tv.seqn, y=tv.y)
    pv.atomic_write_json(mp, man)


def job_is_complete(job: Job, run_dir: Path, tv: TaskView, te: np.ndarray, manifest_digest: str,
                    arm_name: str | None = None) -> tuple[bool, str]:
    p, s = job.path(run_dir, arm_name), job.sidecar(run_dir, arm_name)
    if not s.exists():
        return False, "no sidecar" if p.exists() else "absent"
    try:
        side = pv.read_json(s)
        if not p.exists() or pv.sha256_file(p) != side["sha256"]:
            return False, "checksum"
        if side.get("manifest_digest") != manifest_digest:
            return False, "manifest"
        d = pd.read_parquet(p)
        if list(d.columns) != PRED_COLS or len(d) != len(te):
            return False, "schema/rows"
        if not np.array_equal(d.seqn.to_numpy(), tv.seqn[te]) or not np.array_equal(d.y.to_numpy(), tv.y[te]):
            return False, "ids/labels"
        if not (np.isfinite(d[["p_raw", "p_cal"]].to_numpy()).all() and d[["p_raw", "p_cal"]].stack().between(0, 1).all()):
            return False, "probabilities"
    except Exception as e:  # unreadable/partial sidecar or parquet
        return False, f"unreadable:{type(e).__name__}"
    return True, "ok"


def _quarantine(run_dir: Path, paths: list[Path], reason: str, log) -> None:
    q = run_dir / "quarantine" / time.strftime("%Y%m%d-%H%M%S")
    for p in paths:
        if p.exists():
            dest = q / p.relative_to(run_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            log(f"quarantined {p.relative_to(run_dir)} ({reason})")


def _write_prediction(job: Job, run_dir: Path, tv: TaskView, te, p_raw, p_cal, scope_digest, manifest_digest,
                      extra: dict, arm_name: str | None = None) -> None:
    name = arm_name or job.arm.name
    df = pd.DataFrame({"task": job.task, "arm": name, "repeat": np.int32(job.repeat), "fold": np.int32(job.fold),
                       "seqn": tv.seqn[te], "y": tv.y[te].astype(np.int8), "p_raw": np.asarray(p_raw, np.float64),
                       "p_cal": np.asarray(p_cal, np.float64), "scope_digest": scope_digest})[PRED_COLS]
    if not (np.isfinite(df[["p_raw", "p_cal"]].to_numpy()).all() and df[["p_raw", "p_cal"]].stack().between(0, 1).all()):
        raise ValueError(f"{name}: invalid probabilities")
    p = pv.atomic_write_parquet(job.path(run_dir, name), df)
    pv.atomic_write_json(job.sidecar(run_dir, name), {
        "sha256": pv.sha256_file(p), "n": len(df), "test_ids_digest": pv.ids_digest(df.seqn), "manifest_digest": manifest_digest,
        "labels_digest": pv.sha256_array(df.y.to_numpy()), "arm": name, "arm_spec_digest": pv.digest(job.arm.spec_dict()),
        "scope_digest": scope_digest, **extra})


def _json_safe(info: dict) -> dict:
    out = {}
    for k, v in info.items():
        if isinstance(v, np.ndarray):
            if v.size <= 64:
                out[k] = v.tolist()
            else:
                out[k] = {"array_sha256": pv.sha256_array(v), "shape": list(v.shape)}
        elif isinstance(v, dict):
            out[k] = _json_safe(v)
        else:
            out[k] = v
    return out


# ------------------------------------------------------------------ main entry
def run_experiment(cfg: dict | None = None, run_name: str | None = None, tasks: list[str] | None = None,
                   arm_names: list[str] | None = None, max_hours: float | None = None, dry_run: bool = False,
                   ds: Dataset | None = None, out_root: Path | None = None) -> Path:
    cfg = cfg or load_config()
    run_name = run_name or cfg["run"]["name"]
    run_dir = (out_root or OUTPUTS) / run_name
    seed = cfg["run"]["seed"]
    # ---------------- everything below up to the manifest check is READ-ONLY with respect to run_dir
    ds = ds if ds is not None else build_dataset(cfg, log=print)
    if cfg["run"].get("subsample"):
        ds = ds.subsample(int(cfg["run"]["subsample"]), seed)
    # The manifest/splits ALWAYS cover every configured task and arm; --tasks/--arms only filter which jobs run, so a
    # multi-session benchmark can be executed in subsets under one immutable manifest.
    task_views = {n: TaskView(ds, n, t) for n, t in cfg["tasks"].items()}
    folds = {n: make_folds(tv.y, cfg["cv"]["n_splits"], max(cfg["cv"]["repeats_light"], cfg["cv"]["repeats_heavy"]),
                           seed, cfg["cv"]["stratify"]) for n, tv in task_views.items()}
    arms = resolve_arms(cfg)
    manifest = make_manifest(cfg, ds, task_views, folds, arms)
    _check_or_write_manifest(run_dir, manifest, print)                 # raises BEFORE any mutation on mismatch
    mdig = pv.digest(pv.jsonable(manifest))
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    log = get_logger(f"pat_mm.runner.{run_name}", run_dir / "logs" / "runner.log").info
    if not (run_dir / "config_snapshot.yaml").exists():
        pv.atomic_write_text(run_dir / "config_snapshot.yaml", yaml.safe_dump(cfg, sort_keys=False))
        pv.atomic_write_json(run_dir / "env.json", {**env_info(), **host_info()})
    _persist_splits(run_dir, task_views, folds)
    if cfg["run"].get("subsample"):
        log(f"SUBSAMPLED dataset to {len(ds)} participants (smoke mode)")
    for tv in task_views.values():
        log(f"task {tv.summary()}")
    jobs = plan_jobs(cfg, task_views, arms, log, tasks, arm_names)
    todo, stale = [], []
    for j in jobs:
        tr, te = split(folds[j.task], j.repeat, j.fold)
        ok, why = job_is_complete(j, run_dir, task_views[j.task], te, mdig)
        if not ok:
            todo.append(j)
            if why not in ("absent",):
                stale.append((j, why))
    by_group = pd.Series([j.group for j in todo], dtype=object).value_counts().to_dict()
    log(f"planned jobs: {len(jobs)} | complete: {len(jobs) - len(todo)} | to run: {len(todo)} {by_group}")
    if dry_run:
        return run_dir
    for j, why in stale:
        _quarantine(run_dir, [j.path(run_dir), j.sidecar(run_dir)], why, log)

    ctx = Context(ds, cfg, embed_cache_dir=run_dir / "cache" / "emb", log=log)
    ctx.artifact_dir = run_dir / "checkpoints"
    by_name = {a.name: a for a in resolve_arms(cfg, include_disabled=True)}
    stack_bases = {b for a in arms if a.act == "stack" for b in a.bases}
    timer = StageTimer(run_dir / "logs" / "stages.jsonl")
    t_start = time.time()
    budget_s = (max_hours if max_hours is not None else cfg["run"].get("max_hours", 1e9)) * 3600
    n_done = n_fail = 0
    stopped = False
    with ResourceMonitor(run_dir / "logs" / "resource.csv", interval=cfg["run"].get("resource_interval_s", 5)) as mon:
        for i, job in enumerate(todo):
            if time.time() - t_start > budget_s:
                log(f"TIME BUDGET reached ({budget_s/3600:.2f} h): {len(todo) - i} jobs left (resume with the same command).")
                stopped = True
                break
            tv = task_views[job.task]
            tr, te = split(folds[job.task], job.repeat, job.fold)
            js = seed + 97 * job.repeat + job.fold
            label = f"{job.task}/{job.arm.name}/r{job.repeat}f{job.fold}"
            if job.arm.act == "stack":
                _load_base_predictions(ctx, run_dir, job, tv, tr, te, by_name, js, mdig)
            try:
                _wait_for_memory(mon, log, cfg["run"].get("min_avail_gb", 1.5))
                seed_rec = set_seed(js)
                with mon.span(label) as st:
                    p, info = arms_mod.fit_predict(job.arm, tv, ctx, tr, te, seed=js, repeat=job.repeat, fold=job.fold)
                p_raw = np.asarray(info.get("p_raw", p), float)
                scope_digest = (info.get("scope") or {}).get("scope_digest", "")
                extra = {"seed": js, "seed_control": seed_rec, "seconds": round(st.seconds, 2),
                         "peak_tree_rss_mb": st.peak_tree_rss_mb, "group": job.group}
                _write_prediction(job, run_dir, tv, te, p_raw, p, scope_digest, mdig, extra)
                for blk, pr in (info.get("test_time_removal") or {}).items():
                    _write_prediction(job, run_dir, tv, te, pr, pr, scope_digest, mdig,
                                      {**extra, "derived_from": job.arm.name, "derivation": f"test-time removal of {blk}"},
                                      arm_name=f"{job.arm.name}__ttrm_{blk}")
                if job.arm.name in stack_bases:
                    from .models.stacking import register_base_prediction
                    register_base_prediction(ctx, job.arm, tv, tr, te, js, p_raw, p)
                fit_p = run_dir / "logs" / "fits" / job.task / job.arm.name / f"{job.stem()}.json"
                pv.atomic_write_json(fit_p, _json_safe({k: v for k, v in info.items() if k not in ("p_raw", "test_time_removal")}))
                row = {"task": job.task, "arm": job.arm.name, "repeat": job.repeat, "fold": job.fold, "group": job.group,
                       "n_train": int(len(tr)), "n_test": int(len(te)), "test_events": int(tv.y[te].sum()),
                       "test_auroc_descriptive": round(auroc(tv.y[te], p), 4),
                       **{f"res_{k}": v for k, v in st.as_dict().items() if k != "label"}}
                with open(run_dir / "logs" / "jobs.jsonl", "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                n_done += 1
            except Exception as e:
                n_fail += 1
                log(f"FAILED {label}: {e!r}")
                with open(run_dir / "logs" / "failures.jsonl", "a") as f:
                    f.write(json.dumps({"job": label, "error": repr(e), "trace": traceback.format_exc()}) + "\n")
            if (i + 1) % 25 == 0 or job.arm.heavy:
                el = time.time() - t_start
                lt = mon.latest()
                log(f"[{i+1}/{len(todo)}] {label} | elapsed {fmt_seconds(el)} | mem avail {lt.get('sys_avail_gb')} GB "
                    f"| swap {lt.get('swap_used_gb')} | telemetry {lt.get('telemetry_status')}")
        timer.log({"stage": "run", "embed_stats": ctx.stats, "seconds": round(time.time() - t_start, 1)})
    all_jobs = plan_jobs(cfg, task_views, arms, lambda *a: None)          # whole manifest, not this session's subset
    remaining = sum(1 for j in all_jobs if not job_is_complete(j, run_dir, task_views[j.task], split(folds[j.task], j.repeat, j.fold)[1], mdig)[0])
    status = {"complete": remaining == 0, "planned": len(all_jobs), "remaining": remaining,
              "session_subset": {"tasks": tasks, "arms": arm_names, "planned": len(jobs)}, "ran_this_call": n_done,
              "failed_this_call": n_fail, "budget_stop": stopped, "manifest_digest": mdig,
              "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    pv.atomic_write_json(run_dir / "run_status.json", status)
    log(f"run status: {status}")
    return run_dir


def _load_base_predictions(ctx, run_dir, job, tv, tr, te, by_name, js, mdig) -> None:
    """Make completed base-arm outer predictions (same task/repeat/fold/seed) reusable by the L6 refit step."""
    from .models.stacking import register_base_prediction
    for b in job.arm.bases:
        bj = Job(job.task, by_name[b], job.repeat, job.fold, job.group)
        ok, _ = job_is_complete(bj, run_dir, tv, te, mdig)
        if ok:
            d = pd.read_parquet(bj.path(run_dir))
            register_base_prediction(ctx, by_name[b], tv, tr, te, js, d.p_raw.to_numpy(), d.p_cal.to_numpy())


def _wait_for_memory(mon: ResourceMonitor, log, min_avail_gb: float = 1.5, tries: int = 4) -> None:
    """Don't start a job into memory pressure. Unknown availability (denied telemetry) is logged, not faked."""
    import gc
    for k in range(tries):
        avail = mon.latest().get("sys_avail_gb")
        if avail is None:
            log("available-memory telemetry unavailable: proceeding without the memory guard")
            return
        if avail >= min_avail_gb:
            return
        log(f"low memory ({avail} GB available): gc + wait ({k+1}/{tries})")
        gc.collect()
        try:
            import keras
            keras.backend.clear_session()
        except Exception:
            pass
        time.sleep(20)
