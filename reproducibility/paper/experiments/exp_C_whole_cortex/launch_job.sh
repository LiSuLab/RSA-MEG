#!/bin/bash
# q2mod job wrapper (DV-C16 / DV-C17). Usage:  launch_job.sh JOBNAME script.py args...
# Runs  nice -n 10 $R/venv/bin/python -B real/q2mod/code/<script> args  with BLAS/OMP threads = 1 and
# PYTHONDONTWRITEBYTECODE=1 (the frozen v3 tree stays untouched), logs to real/q2mod/logs/JOBNAME.log, ps snapshots
# before/after into real/q2mod/logs/, status real/q2mod/status/RUNNING_JOBNAME.json -> DONE_JOBNAME.json or
# FAILED_JOBNAME.json with the exit code. Never signals any process.
set -u
R=${RSA_MEEG_ROOT:?}
Q=$R/revision_20261204_v3/real/q2mod
JOB=$1; shift
SCRIPT=$1; shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$Q" || exit 1
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$Q/logs/ps_before_$JOB.txt"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
CMD="nice -n 10 $R/venv/bin/python -B $Q/code/$SCRIPT $*"
printf '{"job":"%s","pid":%s,"start":"%s","command":"%s"}\n' "$JOB" "$$" "$START" "$CMD" > "$Q/status/RUNNING_$JOB.json"
/usr/bin/time -l nice -n 10 "$R/venv/bin/python" -B "$Q/code/$SCRIPT" "$@" > "$Q/logs/$JOB.log" 2>&1
RC=$?
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$Q/logs/ps_after_$JOB.txt"
KIND=DONE; [ $RC -ne 0 ] && KIND=FAILED
WALL=$(grep -E ' real ' "$Q/logs/$JOB.log" | tail -1 | awk '{print $1}')
RSS=$(grep -E 'maximum resident set size' "$Q/logs/$JOB.log" | tail -1 | awk '{print $1}')
printf '{"job":"%s","pid":%s,"start":"%s","end":"%s","exit_code":%s,"wall_s":"%s","max_rss_bytes":"%s","command":"%s"}\n' \
  "$JOB" "$$" "$START" "$END" "$RC" "$WALL" "$RSS" "$CMD" > "$Q/status/${KIND}_$JOB.json"
rm -f "$Q/status/RUNNING_$JOB.json"
exit $RC
