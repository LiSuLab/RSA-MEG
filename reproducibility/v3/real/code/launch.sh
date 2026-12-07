#!/bin/bash
# W-C job wrapper. Usage (from anywhere):
#   nohup real/code/launch.sh JOBNAME python_script.py args... >/dev/null 2>&1 &
# Runs  nice -n 10 $R/venv/bin/python real/code/<script> args  with BLAS/OMP threads = 1, logs to
# logs/JOBNAME.log, snapshots ps before/after into logs/, and writes status/RUNNING_JOBNAME.json then
# status/DONE_JOBNAME.json (or FAILED_JOBNAME.json) with the exit code. Never signals other processes.
set -u
R=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03
V=$R/revision_20261204_v3
JOB=$1; shift
SCRIPT=$1; shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$R" || exit 1
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$V/logs/ps_before_$JOB.txt"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
CMD="nice -n 10 venv/bin/python revision_20261204_v3/real/code/$SCRIPT $*"
printf '{"job":"%s","pid":%s,"start":"%s","command":"%s"}\n' "$JOB" "$$" "$START" "$CMD" > "$V/status/RUNNING_$JOB.json"
/usr/bin/time -l nice -n 10 venv/bin/python "revision_20261204_v3/real/code/$SCRIPT" "$@" > "$V/logs/$JOB.log" 2>&1
RC=$?
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$V/logs/ps_after_$JOB.txt"
KIND=DONE; [ $RC -ne 0 ] && KIND=FAILED
WALL=$(grep -E ' real ' "$V/logs/$JOB.log" | tail -1 | awk '{print $1}')
RSS=$(grep -E 'maximum resident set size' "$V/logs/$JOB.log" | tail -1 | awk '{print $1}')
printf '{"job":"%s","pid":%s,"start":"%s","end":"%s","exit_code":%s,"wall_s":"%s","max_rss_bytes":"%s","command":"%s"}\n' \
  "$JOB" "$$" "$START" "$END" "$RC" "$WALL" "$RSS" "$CMD" > "$V/status/${KIND}_$JOB.json"
rm -f "$V/status/RUNNING_$JOB.json"
exit $RC
