"""Build (and persist) the analysis dataset; print cohort sizes, label prevalence, cohort flow and block availability.

  --rebuild              rebuild tables from raw NHANES files and PERSIST them (force_rebuild=True, cache=True)
  --rebuild-actigraphy   also rebuild the minute arrays (MIMS/wear/QC) from the PhysioNet files
"""
import argparse

import pandas as pd

from pat_mm.config import load_config
from pat_mm.data.dataset import TaskView, build_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="experiment.yaml")
ap.add_argument("--rebuild", action="store_true")
ap.add_argument("--rebuild-actigraphy", action="store_true")
a = ap.parse_args()
cfg = load_config(a.config)
ds = build_dataset(cfg, cache=True, force_rebuild=a.rebuild or a.rebuild_actigraphy, rebuild_actigraphy=a.rebuild_actigraphy)
print(f"dataset rows (complete-week, any configured wear rule): {len(ds)}; primary rule: {ds.cohort_rule}")
print(pd.DataFrame([TaskView(ds, n, t).summary() for n, t in cfg["tasks"].items()]).to_string(index=False))
print((ds.avail.mean() * 100).round(1).sort_values().to_string())
