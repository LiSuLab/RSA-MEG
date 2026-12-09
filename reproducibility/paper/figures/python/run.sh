#!/bin/bash
# run.sh -- EXEC-FIGD v4: run one script with the v3 figure interpreter ($R/venv/bin/python: python 3.13.9,
# numpy 2.3.3, matplotlib 3.10.6), nice 10, -I -B, no bytecode; log to $F/logs/<script>.log
R=${RSA_MEEG_ROOT:?}
F=$R/revision_20261204_v3/figures/v4
cd "$F/code" || exit 1
S=$1; shift
nice -n 10 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  "$R/venv/bin/python" -I -B "$S" "$@" > "$F/logs/${S%.py}.log" 2>&1
rc=$?
echo "$S rc=$rc"; tail -4 "$F/logs/${S%.py}.log"
exit $rc
