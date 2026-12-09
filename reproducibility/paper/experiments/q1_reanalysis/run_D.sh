#!/bin/sh
# DV-B15 runner: unit tests, then the reanalysis. Writes status/RUNNING_D.json at start and status/DONE_D.json
# (with exit codes) at the end; logs in logs/. One worker, nice -n 10, single-threaded BLAS.
R=${RSA_MEEG_ROOT:?}
V=$R/revision_20261204_v3
H=$V/sim/q1_v4
PY=$R/venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf '{"step": "D", "pid": %s, "start_utc": "%s", "host": "%s"}\n' "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(hostname)" > $H/status/RUNNING_D.json
cd $H/code || exit 9
nice -n 10 $PY -B test_q1lib.py > $H/logs/unit_tests.log 2>&1
t=$?
if [ $t -eq 0 ]; then
  nice -n 10 $PY -B q1_reanalysis.py > $H/logs/q1_reanalysis.log 2>&1
  e=$?
else
  e=10
fi
printf '{"step": "D", "end_utc": "%s", "exit_code": %s, "unit_tests_exit": %s, "note": "exit 0 = all regression checks PASS; 2 = run complete with >= 1 FAIL; 10 = unit tests failed"}\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$e" "$t" > $H/status/DONE_D.json
exit $e
