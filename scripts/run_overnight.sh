#!/usr/bin/env bash
# Overnight launcher: keeps the Mac awake (caffeinate), resumable, logs to outputs/<run>/logs/.
# PLUG IN POWER and keep the lid open (or use an external display) so the M3 doesn't throttle/sleep.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:-main}
HOURS=${2:-10}
source .venv/bin/activate
caffeinate -dimsu python scripts/03_run_experiments.py --run-name "$RUN" --max-hours "$HOURS" 2>&1 | tee -a "outputs/${RUN}_stdout.log"
python scripts/04_make_report.py --run-name "$RUN" 2>&1 | tee -a "outputs/${RUN}_stdout.log"
