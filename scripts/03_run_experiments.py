"""Run the experiment grid (resumable). Examples:
  python scripts/03_run_experiments.py --dry-run
  python scripts/03_run_experiments.py --config smoke.yaml
  caffeinate -dimsu python scripts/03_run_experiments.py --max-hours 10     # overnight (see scripts/run_overnight.sh)
"""
import argparse
from pat_mm.config import load_config
from pat_mm.runner import run_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="experiment.yaml")
ap.add_argument("--run-name", default=None)
ap.add_argument("--tasks", nargs="*", default=None)
ap.add_argument("--arms", nargs="*", default=None)
ap.add_argument("--max-hours", type=float, default=None)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
run_experiment(load_config(a.config), a.run_name, a.tasks, a.arms, a.max_hours, a.dry_run)
