"""PAT-S/M/L speed + memory benchmark on this machine (decides whether PAT-L can run locally).

Each (size, batch) configuration runs in its OWN subprocess so that an out-of-memory kill or timeout cannot take the
notebook/runner down. The parent samples the child's RSS and the system memory/thermal state while it runs.

  python -m pat_mm.bench --size L --batch 4 --steps 3      # one config (prints a JSON line)
  pat_mm.bench.run_suite(...)                              # whole grid -> DataFrame
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil

from .utils.resources import ResourceMonitor, swap_used_gb, sys_available_gb, thermal_speed_limit


def bench_once(size: str, batch_size: int, steps: int = 3, input_size: int = 10080, infer_samples: int = 32) -> dict:
    """Run inside a fresh process. Times train steps (fwd+bwd+update) and inference with random data."""
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras
    from .models import pat_keras
    rng = np.random.default_rng(0)
    x = rng.standard_normal((batch_size, input_size)).astype("float32")
    y = (rng.random((batch_size, 1)) > 0.5).astype("float32")
    t0 = time.perf_counter()
    model = pat_keras.build_classifier(size, pretrained=False)
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="binary_crossentropy")
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.train_on_batch(x, y)  # includes graph tracing
    first_s = time.perf_counter() - t0
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        model.train_on_batch(x, y)
        times.append(time.perf_counter() - t0)
    xi = rng.standard_normal((infer_samples, input_size)).astype("float32")
    model.predict(xi[:batch_size], batch_size=batch_size, verbose=0)
    t0 = time.perf_counter()
    model.predict(xi, batch_size=max(batch_size, 8), verbose=0)
    infer_s = (time.perf_counter() - t0) / infer_samples
    step = float(np.median(times))
    return {"size": size, "batch": batch_size, "n_params": int(model.count_params()), "build_s": round(build_s, 2),
            "first_step_s": round(first_s, 2), "step_s": round(step, 3), "train_s_per_sample": round(step / batch_size, 4),
            "infer_s_per_sample": round(infer_s, 4), "steps_timed": steps}


def _run_child(size: str, batch: int, steps: int, timeout_s: int, mon: ResourceMonitor | None,
               min_avail_gb: float = 1.0, max_swap_growth_gb: float = 4.0) -> dict:
    """Run one config in a subprocess. Killed if system-available memory drops below `min_avail_gb` or swap grows
    by more than `max_swap_growth_gb` (protects the machine: macOS would otherwise thrash instead of OOM-killing)."""
    swap0 = swap_used_gb()                     # None if the OS denies swap statistics (recorded, not faked)
    cmd = [sys.executable, "-m", "pat_mm.bench", "--size", size, "--batch", str(batch), "--steps", str(steps)]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ps = psutil.Process(p.pid)
    peak, min_avail, status, swap_peak = 0.0, None, "ok", None
    while p.poll() is None:
        try:
            rss = ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
            peak = max(peak, rss / 1e9)
        except psutil.Error:
            pass
        avail = sys_available_gb()
        if avail is not None:
            min_avail = avail if min_avail is None else min(min_avail, avail)
        sw = swap_used_gb()
        if sw is not None:
            swap_peak = sw if swap_peak is None else max(swap_peak, sw)
        swap_growth = (sw - swap0) if (sw is not None and swap0 is not None) else None
        if (avail is not None and avail < min_avail_gb) or (swap_growth is not None and swap_growth > max_swap_growth_gb):
            p.kill()
            status = "killed_low_memory"
            break
        if time.time() - t0 > timeout_s:
            p.kill()
            status = "timeout"
            break
        time.sleep(0.5)
    out, err = p.communicate()
    row = {"size": size, "batch": batch, "status": status, "wall_s": round(time.time() - t0, 1),
           "peak_rss_gb": round(peak, 2), "min_sys_avail_gb": None if min_avail is None else round(min_avail, 2),
           "swap_growth_gb": None if (swap_peak is None or swap0 is None) else round(swap_peak - swap0, 2),
           "swap_telemetry": "ok" if swap0 is not None else "unavailable", "speed_limit_after": thermal_speed_limit()}
    if status == "ok" and p.returncode == 0:
        line = [l for l in out.splitlines() if l.startswith("{")]
        if line:
            row.update(json.loads(line[-1]))
        else:
            row["status"] = "no_output"
    elif status == "ok":
        row["status"] = f"crashed(rc={p.returncode})"  # rc -9 = killed by the OS (almost certainly out of memory)
        row["stderr_tail"] = err.strip().splitlines()[-1][:200] if err.strip() else ""
    return row


def run_suite(sizes=("S", "M", "L"), batches=(4, 8, 16, 32), steps: int = 3, timeout_s: int = 900,
              min_avail_gb: float = 1.0, log=print) -> pd.DataFrame:
    """For each size try batch sizes in ASCENDING order and stop at the first that fails (memory/timeout/crash).

    Ascending order means the memory-hungry configurations are only attempted after smaller ones have succeeded.
    """
    rows = []
    for s in sizes:
        for b in sorted(batches):
            log(f"bench PAT-{s} batch={b} ...")
            r = _run_child(s, b, steps, timeout_s, None, min_avail_gb)
            rows.append(r)
            log(f"   -> {r['status']} step={r.get('step_s')}s peakRSS={r['peak_rss_gb']}GB minAvail={r['min_sys_avail_gb']}GB")
            if r["status"] != "ok":
                break
    return pd.DataFrame(rows)


def estimate_finetune_hours(row: pd.Series | dict, n_participants: int, epochs: int, n_splits: int = 5, repeats: int = 1,
                            val_fraction: float = 0.2, n_tasks: int = 1) -> dict:
    """Extrapolate fine-tune wall time from measured per-sample train/infer cost.

    cost per fold = train_s_per_sample * n_train_inner * epochs + infer (val every epoch + test once).
    Epochs is the MAXIMUM; early stopping usually ends sooner, so this is an upper-ish bound.
    """
    n_train = n_participants * (1 - 1 / n_splits)
    n_inner = n_train * (1 - val_fraction)
    n_val = n_train * val_fraction
    n_test = n_participants / n_splits
    per_fold = (row["train_s_per_sample"] * n_inner + row["infer_s_per_sample"] * n_val) * epochs + row["infer_s_per_sample"] * n_test
    total = per_fold * n_splits * repeats * n_tasks
    return {"sec_per_fold_max": per_fold, "hours_per_task_max": per_fold * n_splits * repeats / 3600, "hours_total_max": total / 3600}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=["S", "M", "L"])
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    print(json.dumps(bench_once(a.size, a.batch, a.steps)))


if __name__ == "__main__":
    main()
