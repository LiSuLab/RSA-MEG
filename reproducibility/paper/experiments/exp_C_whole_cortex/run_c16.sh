#!/bin/bash
# DV-C16 (Experiment C) driver. NOT to be run before the gate: refuses unless real/q2mod/qc/GATE_C_APPROVED exists
# (created only after the lead relays the checker's approval).
# Usage:  nohup real/q2mod/code/run_c16.sh > real/q2mod/logs/driver_c16.log 2>&1 &
# Before step 1: the code md5s must match the latest frozen appendix addendum (verify_code.py; exit 5), no q2mod
# job may be running (exit 6), and the previous run's master and per-job status files are moved to
# real/q2mod/logs/superseded/status_<X>_<UTC>/ (addendum 1, MINOR-3 and MINOR-8).
# Steps: (1) per-listener jobs c16_subject.py for E1 E6 E7 E9 E10 E11 E13 E18 (fusion arms for the 6 MEG+EEG
# listeners, EEG subsets for all 8), at most 6 at once (xargs -P 6), each through launch_job.sh (nice -n 10, 1 thread,
# status RUNNING/DONE/FAILED, ps snapshots); (2) group summaries c16_group.py; (3) master status file
# real/q2mod/status/DONE_C (or FAILED_C; JSON content) listing every job's exit code. Re-running skips finished listeners.
set -u
R=${RSA_MEEG_ROOT:?}
Q=$R/revision_20261204_v3/real/q2mod
L=$Q/code/launch_job.sh
P=${C16_WORKERS:-6}
[ "$P" -le 6 ] || { echo "worker cap is 6"; exit 2; }
[ -e "$Q/qc/GATE_C_APPROVED" ] || { echo "gate: real/q2mod/qc/GATE_C_APPROVED missing; not launching"; exit 3; }
[ -e "$Q/results/c16/eeg_fps_channels.json" ] || { echo "frozen channel file missing"; exit 4; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$R/venv/bin/python" -B "$Q/code/verify_code.py" || { echo "code md5s differ from the frozen appendix/addendum; not launching"; exit 5; }
for f in "$Q"/status/RUNNING_*; do
  [ -e "$f" ] && { echo "a q2mod job is running or left a stale status ($f); not launching"; exit 6; }
done
ARCH=$Q/logs/superseded/status_C_$(date -u +%Y%m%dT%H%M%SZ)
for f in "$Q/status/DONE_C" "$Q/status/FAILED_C"; do
  [ -e "$f" ] && { mkdir -p "$ARCH"; mv "$f" "$ARCH/"; }
done
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '{"job":"C","pid":%s,"start":"%s"}\n' "$$" "$START" > "$Q/status/RUNNING_C"
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$Q/logs/ps_before_C.txt"
SUBJ="E1 E6 E7 E9 E10 E11 E13 E18"
JOBS=$Q/qc/c16_jobs.txt
: > "$JOBS"
for s in $SUBJ; do echo "c16_$s c16_subject.py $s" >> "$JOBS"; done
for j in $(awk '{print $1}' "$JOBS") c16_group; do
  for k in DONE FAILED; do
    [ -e "$Q/status/${k}_$j.json" ] && { mkdir -p "$ARCH"; mv "$Q/status/${k}_$j.json" "$ARCH/"; }
  done
done
xargs -P "$P" -L 1 "$L" < "$JOBS"
"$L" c16_group c16_group.py
FAIL=0; LIST=""
for j in $(awk '{print $1}' "$JOBS") c16_group; do
  if [ -e "$Q/status/DONE_$j.json" ]; then LIST="$LIST\"$j\":0,"; else LIST="$LIST\"$j\":1,"; FAIL=1; fi
done
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$Q/logs/ps_after_C.txt"
KIND=DONE; [ $FAIL -ne 0 ] && KIND=FAILED
printf '{"job":"C","pid":%s,"start":"%s","end":"%s","exit_code":%s,"jobs":{%s}}\n' "$$" "$START" "$END" "$FAIL" "${LIST%,}" > "$Q/status/${KIND}_C"
rm -f "$Q/status/RUNNING_C"
exit $FAIL
