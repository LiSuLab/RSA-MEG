#!/bin/bash
# W-C adaptive job queue (DV-C13). Usage: nohup real/code/wc_queue.sh JOBFILE > logs/wc_queue_<tag>.log 2>&1 &
# JOBFILE lines: "JOB SCRIPT ARGS..." (venv python via launch.sh) or "trans JOB SCRIPT ARGS..." (trans-py312 via
# launch_trans.sh). Jobs already DONE are skipped. Keeps the W-C total <= WC_CAP (6):
#  - while the stage-2/3 driver's xargs (DRIVER_XARGS_PID) is alive it holds DRIVER_WORKERS slots, so the queues
#    together run at most WC_CAP - DRIVER_WORKERS jobs (shared pid file, mkdir lock: several queues may run);
#  - afterwards at most WC_CAP minus every running W-C job (status/RUNNING_*, W-B's sim_* excluded).
# Never signals any process (liveness via ps -p). Inherits the environment (WC_MODELS_FROZEN pin).
set -u
QF=$1
R=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03
V=$R/revision_20261204_v3
CAP=${WC_CAP:-6}
DPID=${DRIVER_XARGS_PID:-0}
DW=${DRIVER_WORKERS:-5}
PIDS=$V/status/.wc_queue_pids
LOCK=$V/status/.wc_queue_lock
touch "$PIDS"
alive() { ps -p "$1" > /dev/null 2>&1; }
n_queue() { local n=0; while read -r p; do [ -n "$p" ] && alive "$p" && n=$((n+1)); done < "$PIDS"; echo $n; }
n_wc() { ls "$V/status" | grep '^RUNNING_' | grep -vc '^RUNNING_sim_'; }
free_slots() {
  if [ "$DPID" != 0 ] && alive "$DPID"; then echo $((CAP - DW - $(n_queue))); else echo $((CAP - $(n_wc))); fi
}
while read -r first rest; do
  [ -z "${first:-}" ] && continue
  case "$first" in \#*) continue;; esac
  if [ "$first" = trans ]; then L=$V/real/code/launch_trans.sh; set -- $rest; else L=$V/real/code/launch.sh; set -- $first $rest; fi
  JOB=$1
  if [ -e "$V/status/DONE_$JOB.json" ]; then echo "$(date -u +%FT%TZ) skip $JOB (DONE)"; continue; fi
  while :; do
    if mkdir "$LOCK" 2> /dev/null; then
      if [ "$(free_slots)" -gt 0 ]; then
        nohup "$L" "$@" > /dev/null 2>&1 &
        echo $! >> "$PIDS"
        echo "$(date -u +%FT%TZ) launched $JOB pid $! ($L)"
        sleep 3
        rmdir "$LOCK"
        break
      fi
      rmdir "$LOCK"
    fi
    sleep 20
  done
done < "$QF"
wait
echo "$(date -u +%FT%TZ) queue $QF finished; FAILED: $(ls $V/status | grep -c '^FAILED_')"
