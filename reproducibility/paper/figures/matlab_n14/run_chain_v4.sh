#!/bin/sh
# run_chain_v4.sh (EXEC-FIG, stage 1): run the given v4 package scripts one after another (MATLAB -batch, nice 10,
# current folder = $M/code for the ft_trackusage shim; maxNumCompThreads(2) is set in mv4_setup). One log and one
# RUNNING_/DONE_ status file per script.
M=${RSA_MEEG_ROOT:?}/revision_20261204_v3/figures/matlab_v4
cd "$M/code" || exit 1
for s in "$@"; do
  date -u +%FT%TZ > "$M/status/RUNNING_${s}"
  rm -f "$M/status/DONE_${s}"
  nice -n 10 ${MATLAB:-matlab} -batch "$s" > "$M/logs/${s}.log" 2>&1
  rc=$?
  { echo "$rc"; date -u +%FT%TZ; } > "$M/status/DONE_${s}"
  rm -f "$M/status/RUNNING_${s}"
done
