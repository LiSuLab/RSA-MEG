#!/bin/sh
# Pre-freeze chain (everything before the gate; no nulls, no grid): caches -> cache QC gates -> Experiment B -> unit tests ->
# bit-identity QC -> smoke + timing. Status: status/RUNNING_prefreeze, status/DONE_prefreeze (exit codes per step).
#   cd $V/sim/q2mod && nohup sh code/prefreeze_q2.sh > logs/prefreeze_q2.log 2>&1 &
Q2=${RSA_MEEG_ROOT:?}/revision_20261204_v3/sim/q2mod
PY=${RSA_MEEG_ROOT:?}/venv/bin/python
cd "$Q2" || exit 1
export PYTHONDONTWRITEBYTECODE=1
echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) pid $$" > status/RUNNING_prefreeze
st() { nice -n 10 "$@"; }
st $PY -B code/build_q2cache.py head --jobs 4 > logs/cache_head.log 2>&1; e1=$?
st $PY -B code/build_q2cache.py group > logs/cache_group.log 2>&1; e2=$?
st $PY -B code/build_q2cache.py qc > logs/cache_qc.log 2>&1; e3=$?
st $PY -B code/expB.py check-v3 > logs/expB_check_v3.log 2>&1; e4=$?
st $PY -B code/expB.py heads --jobs 4 > logs/expB_heads.log 2>&1; e5=$?
st $PY -B code/expB.py group > logs/expB_group.log 2>&1; e6=$?
st $PY -B code/test_q2.py > logs/unit_tests.log 2>&1; e7=$?
st $PY -B code/run_q2.py qc-identity > logs/qc_identity.log 2>&1; e8=$?
rm -rf smoke
sleep 60
st $PY -B code/run_q2.py smoke --n 4 --jobs 8 > logs/smoke.log 2>&1; e9=$?
st $PY -B code/smoke_eval.py > logs/smoke_eval.log 2>&1; e10=$?
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ) cache_head=$e1 cache_group=$e2 cache_qc=$e3 expB_check_v3=$e4 expB_heads=$e5 expB_group=$e6 unit_tests=$e7 qc_identity=$e8 smoke=$e9 smoke_eval=$e10" > status/DONE_prefreeze
rm -f status/RUNNING_prefreeze
