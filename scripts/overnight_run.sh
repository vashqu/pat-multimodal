#!/bin/zsh
# Durable benchmark session: train (resumable; validated sidecars skip completed jobs) -> final reports (10,000
# bootstrap replicates; a failing report is recorded in report/REPORT_ERRORS.log and never touches training outputs)
# -> RUNS_SUMMARY.md handoff. Launch detached with caffeinate, e.g.
#   nohup caffeinate -dimsu scripts/overnight_run.sh scientific_main_v3 10 > outputs/scientific_main_v3.session.log 2>&1 &
# Resume = the same command (same run name).
set -u
RUN=${1:?run name}; HOURS=${2:-10}; NBOOT=${3:-10000}
ROOT=${0:A:h:h}
cd "$ROOT" || exit 2
PY=.venv/bin/python
OUT=outputs/$RUN
mkdir -p "$OUT/report"
echo "$$ $(date '+%Y-%m-%d %H:%M:%S') wrapper" > "$OUT/run.pid"
echo "=== $(date '+%F %T') training start: run=$RUN max_hours=$HOURS pid=$$"
$PY scripts/03_run_experiments.py --config experiment.yaml --run-name "$RUN" --max-hours "$HOURS"
TRAIN_RC=$?
echo "=== $(date '+%F %T') training exit code $TRAIN_RC"
echo "$TRAIN_RC $(date '+%F %T')" > "$OUT/train_exit_code.txt"
rep() {   # rep <log-name> <args...>
  local name=$1; shift
  echo "=== $(date '+%F %T') report $name: $*"
  if ! $PY scripts/04_make_report.py --run-name "$RUN" --n-boot "$NBOOT" "$@" > "$OUT/report/report_$name.log" 2>&1; then
    echo "$(date '+%F %T') REPORT FAILED: $name ($*) -> $OUT/report/report_$name.log" | tee -a "$OUT/report/REPORT_ERRORS.log"
    tail -20 "$OUT/report/report_$name.log" >> "$OUT/report/REPORT_ERRORS.log"
  fi
}
rep common   --estimand mean-within-fold --repeats common --strata --survey
rep alllight --estimand mean-within-fold --repeats all-light --strata --survey
rep bagged   --repeats all-light --bagged
$PY scripts/10_runs_summary.py --run-name "$RUN" \
  --resume-cmd "cd $ROOT && nohup caffeinate -dimsu scripts/overnight_run.sh $RUN $HOURS > outputs/$RUN.session.log 2>&1 &" \
  || echo "$(date '+%F %T') RUNS_SUMMARY generation failed" | tee -a "$OUT/report/REPORT_ERRORS.log"
echo "=== $(date '+%F %T') session done (training rc=$TRAIN_RC)"
