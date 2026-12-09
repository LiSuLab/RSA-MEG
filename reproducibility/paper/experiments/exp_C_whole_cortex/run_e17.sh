#!/bin/bash
# DV-C17 (Experiment E) driver. NOT to be run before the lead's go (after the simulation grid): refuses unless
# real/q2mod/qc/GATE_E_APPROVED exists.
# Usage:  nohup real/q2mod/code/run_e17.sh > real/q2mod/logs/driver_e17.log 2>&1 &
# Before step 1: the code md5s must match the latest frozen appendix addendum (verify_code.py; exit 5), no q2mod
# job may be running (exit 6), and the previous run's master and per-job status files are moved to
# real/q2mod/logs/superseded/status_<X>_<UTC>/ (addendum 1, MINOR-3 and MINOR-8).
# Steps: (1) 9 searchlight jobs e17_subject.py (all 31 windows; 6-playback listeners first) and 9 C8 jobs e17_c8.py
# (4 hypotheses x 10 realisations, A1; --check-m2 first), at most 6 at once (xargs -P 6) through launch_job.sh;
# (2) group step e17_group.py; (3) master status real/q2mod/status/DONE_E (or FAILED_E; JSON content).
set -u
R=${RSA_MEEG_ROOT:?}
Q=$R/revision_20261204_v3/real/q2mod
L=$Q/code/launch_job.sh
P=${E17_WORKERS:-6}
[ "$P" -le 6 ] || { echo "worker cap is 6"; exit 2; }
[ -e "$Q/qc/GATE_E_APPROVED" ] || { echo "gate: real/q2mod/qc/GATE_E_APPROVED missing; not launching"; exit 3; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$R/venv/bin/python" -B "$Q/code/verify_code.py" || { echo "code md5s differ from the frozen appendix/addendum; not launching"; exit 5; }
for f in "$Q"/status/RUNNING_*; do
  [ -e "$f" ] && { echo "a q2mod job is running or left a stale status ($f); not launching"; exit 6; }
done
ARCH=$Q/logs/superseded/status_E_$(date -u +%Y%m%dT%H%M%SZ)
for f in "$Q/status/DONE_E" "$Q/status/FAILED_E"; do
  [ -e "$f" ] && { mkdir -p "$ARCH"; mv "$f" "$ARCH/"; }
done
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '{"job":"E","pid":%s,"start":"%s"}\n' "$$" "$START" > "$Q/status/RUNNING_E"
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$Q/logs/ps_before_E.txt"
JOBS=$Q/qc/e17_jobs.txt
: > "$JOBS"
for s in E2 E10 E17 E3 E4 E9 E14 E15 E18; do echo "e17_sl_$s e17_subject.py $s" >> "$JOBS"; done
for s in E2 E10 E17 E3 E4 E9 E14 E15 E18; do echo "e17_c8_$s e17_c8.py $s --check-m2 first" >> "$JOBS"; done
for j in $(awk '{print $1}' "$JOBS") e17_group; do
  for k in DONE FAILED; do
    [ -e "$Q/status/${k}_$j.json" ] && { mkdir -p "$ARCH"; mv "$Q/status/${k}_$j.json" "$ARCH/"; }
  done
done
xargs -P "$P" -L 1 "$L" < "$JOBS"
"$L" e17_group e17_group.py
FAIL=0; LIST=""
for j in $(awk '{print $1}' "$JOBS") e17_group; do
  if [ -e "$Q/status/DONE_$j.json" ]; then LIST="$LIST\"$j\":0,"; else LIST="$LIST\"$j\":1,"; FAIL=1; fi
done
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$Q/logs/ps_after_E.txt"
KIND=DONE; [ $FAIL -ne 0 ] && KIND=FAILED
printf '{"job":"E","pid":%s,"start":"%s","end":"%s","exit_code":%s,"jobs":{%s}}\n' "$$" "$START" "$END" "$FAIL" "${LIST%,}" > "$Q/status/${KIND}_E"
rm -f "$Q/status/RUNNING_E"
exit $FAIL
