"""Benchmark PAT-S/M/L on this machine: time per training sample, memory, thermal state; extrapolate CV cost.

Runs every (size, batch) in its own subprocess (OOM-safe). Results -> outputs/bench/bench.csv
"""
import argparse
from pathlib import Path
import pandas as pd
from pat_mm import bench
from pat_mm.config import load_config
from pat_mm.paths import OUTPUTS
from pat_mm.utils.resources import ResourceMonitor

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", nargs="+", default=["S", "M", "L"])
ap.add_argument("--batches", nargs="+", type=int, default=[4, 8, 16, 32])
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--timeout", type=int, default=900)
ap.add_argument("--n-participants", type=int, default=4437, help="depression cohort size for extrapolation")
a = ap.parse_args()

cfg = load_config()
out = OUTPUTS / "bench"; out.mkdir(parents=True, exist_ok=True)
with ResourceMonitor(out / "resource.csv", interval=2):
    df = bench.run_suite(a.sizes, a.batches, a.steps, a.timeout)
df.to_csv(out / "bench.csv", index=False)
ok = df[df.status == "ok"].sort_values("train_s_per_sample").drop_duplicates("size")  # best batch per size
ft = cfg["pat"]["finetune"]
rows = []
for _, r in ok.iterrows():
    e = bench.estimate_finetune_hours(r, a.n_participants, ft["max_epochs"], cfg["cv"]["n_splits"], cfg["cv"]["repeats_heavy"],
                                      ft["val_fraction"], n_tasks=1)
    rows.append({"size": r["size"], "batch": r["batch"], "train_s_per_sample": r["train_s_per_sample"], "peak_rss_gb": r["peak_rss_gb"], **e})
est = pd.DataFrame(rows)
est.to_csv(out / "estimates.csv", index=False)
print(df.to_string(index=False)); print(); print(est.round(3).to_string(index=False))
