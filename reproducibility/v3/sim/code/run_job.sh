#!/bin/bash
# Usage: run_job.sh JOB EXPECTED_HOURS script.py [args...]
# Runs one W-B job under nice 10, single-threaded BLAS, with ps snapshots before/after into logs/,
# status/RUNNING_<JOB>.json while running and status/DONE_<JOB>.json at the end. Log: logs/sim_<JOB>.log
set -u
JOB=$1; EXP=$2; shift 2
R=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03
V3=$R/revision_20261204_v3
CODE=$V3/sim/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
mkdir -p $V3/logs $V3/status
ps -Ao pid,ppid,user,lstart,%cpu,rss,command > $V3/logs/ps_before_sim_${JOB}.txt
echo "$(date -u +%FT%TZ) load=$(sysctl -n vm.loadavg) $(memory_pressure | tail -1)" > $V3/logs/sim_${JOB}.log
cat > $V3/status/RUNNING_sim_${JOB}.json <<J
{"job": "sim_${JOB}", "pid": $$, "start_utc": "$(date -u +%FT%TZ)", "command": "$*", "expected_duration_h": $EXP, "host": "$(hostname)", "log": "$V3/logs/sim_${JOB}.log"}
J
nice -n 10 $R/venv/bin/python $CODE/"$@" >> $V3/logs/sim_${JOB}.log 2>&1
RC=$?
ps -Ao pid,ppid,user,lstart,%cpu,rss,command > $V3/logs/ps_after_sim_${JOB}.txt
cat > $V3/status/DONE_sim_${JOB}.json <<J
{"job": "sim_${JOB}", "end_utc": "$(date -u +%FT%TZ)", "exit_code": $RC, "log": "$V3/logs/sim_${JOB}.log"}
J
rm -f $V3/status/RUNNING_sim_${JOB}.json
exit $RC
