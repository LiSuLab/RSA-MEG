#!/bin/bash
# real_meg14 job wrapper (EXEC-PIPE), modelled on real/code/launch.sh. Usage: launch_meg14.sh PIN JOB SCRIPT args...
#   PIN v1: WC_MODELS_FROZEN = real/models/pinned/MODELS_FROZEN_plan_v1.json (as the v3 stage-2/3 jobs, DV-C12)
#   PIN v2: WC_MODELS_FROZEN unset (plan v2, as theory_models.py); PIN q2: set by the q2mod script itself.
# Runs nice -n 10 venv python -I -B real_meg14/code/meg14_run.py JOB SCRIPT args with 1 BLAS/OMP thread; logs to
# real_meg14/logs/JOB.log, ps snapshots before/after, status RUNNING/DONE/FAILED in real_meg14/status. Never signals.
set -u
R=${RSA_MEEG_ROOT:?}
V=$R/revision_20261204_v3
N=$V/real_meg14
PIN=$1; JOB=$2; SCRIPT=$3; shift 3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
case $PIN in
  v1) export WC_MODELS_FROZEN=$V/real/models/pinned/MODELS_FROZEN_plan_v1.json ;;
  v2|q2) unset WC_MODELS_FROZEN ;;
  *) echo "bad pin"; exit 2 ;;
esac
cd "$R" || exit 1
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$N/logs/ps_before_$JOB.txt"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
CMD="nice -n 10 venv/bin/python -I -B $N/code/meg14_run.py $JOB $SCRIPT $*"
printf '{"job":"%s","pid":%s,"start":"%s","pin":"%s","command":"%s"}\n' "$JOB" "$$" "$START" "$PIN" "$CMD" > "$N/status/RUNNING_$JOB.json"
/usr/bin/time -l nice -n 10 venv/bin/python -I -B "$N/code/meg14_run.py" "$JOB" "$SCRIPT" "$@" > "$N/logs/$JOB.log" 2>&1
RC=$?
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$N/logs/ps_after_$JOB.txt"
KIND=DONE; [ $RC -ne 0 ] && KIND=FAILED
WALL=$(grep -E ' real ' "$N/logs/$JOB.log" | tail -1 | awk '{print $1}')
printf '{"job":"%s","pid":%s,"start":"%s","end":"%s","exit_code":%s,"wall_s":"%s","pin":"%s","command":"%s"}\n' \
  "$JOB" "$$" "$START" "$END" "$RC" "$WALL" "$PIN" "$CMD" > "$N/status/${KIND}_$JOB.json"
rm -f "$N/status/RUNNING_$JOB.json"
exit $RC
