#!/bin/sh
# Experiment A (DV-B13) driver: nulls -> thresholds (-> restricted round 2) -> grid (blocks of rounds) -> evaluation -> DONE_ALL.
# Launch (detached; nice applied to every compute step):
#   cd $V/sim/q2mod && nohup sh code/launch_q2.sh > logs/launch_q2.log 2>&1 &
# Options (environment):
#   Q2_JOBS=8            worker cap (run_q2 halves it when the 1-min load > 26 or free memory < 40 %)
#   Q2_R_HI=49           last realisation index of the grid (cut order step 1: R >= 25, i.e. Q2_R_HI >= 24)
#   Q2_BLOCK=10          rounds per grid block (graceful stop between blocks: touch status/STOP_AFTER_BLOCK)
#   Q2_DROP_SITES=""     cut order step 2 (IFG);  Q2_DROP_AMPS="" cut order step 3 (A1)
#   Q2_SKIP_EVAL=0       1 -> stop after the grid
# Status: status/RUNNING_<step> at start, status/DONE_<step> (exit code, UTC) at the end; master status/DONE_ALL.
# Every step re-checks the frozen appendix (code / v3 code / input md5) before computing (run_q2.py check_freeze).

Q2=${RSA_MEEG_ROOT:?}/revision_20261204_v3/sim/q2mod
PY=${RSA_MEEG_ROOT:?}/venv/bin/python
cd "$Q2" || exit 1
export PYTHONDONTWRITEBYTECODE=1        # no bytecode next to the frozen v3 code (loky workers do not inherit -B)
JOBS=${Q2_JOBS:-8}
R_HI=${Q2_R_HI:-49}
BLOCK=${Q2_BLOCK:-10}
DS=${Q2_DROP_SITES:-}
DA=${Q2_DROP_AMPS:-}
SLEEP=180
mkdir -p status logs

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
run_step() {   # run_step <name> <command...>
  name=$1; shift
  echo "start $(utc) pid $$ cmd: $*" > "status/RUNNING_$name"
  nice -n 10 "$@" > "logs/$name.log" 2>&1
  ec=$?
  echo "exit $ec end $(utc)" > "status/DONE_$name"
  rm -f "status/RUNNING_$name"
  return $ec
}
finish() {     # finish <exit code> <message>
  echo "exit $1 end $(utc) $2" > status/DONE_ALL
  exit "$1"
}

[ -e status/DONE_ALL ] && { echo "status/DONE_ALL exists: refusing to start"; exit 1; }
echo "driver pid $$ start $(utc) jobs $JOBS R_HI $R_HI block $BLOCK drop_sites '$DS' drop_amps '$DA'" > status/RUNNING_ALL

# 1. paired nulls n0000-n0999 (500 calibration, 500 validation)
run_step nulls $PY -B code/run_q2.py null --start 0 --n 1000 --jobs "$JOBS" || finish 11 "nulls failed"
sleep $SLEEP

# 2. thresholds round 1 (exit 3 = a gate key failed -> restricted round 2)
run_step thresholds $PY -B code/evaluate_q2.py thresholds
ec=$?
if [ $ec -eq 3 ]; then
  sleep $SLEEP
  run_step nulls_round2 $PY -B code/run_q2.py null --start 1000 --n 1000 --round2 --jobs "$JOBS" || finish 13 "round-2 nulls failed"
  run_step thresholds_round2 $PY -B code/evaluate_q2.py thresholds2 || finish 14 "round-2 thresholds failed"
elif [ $ec -ne 0 ]; then
  finish 12 "thresholds failed"
fi
sleep $SLEEP

# 3. grid, realisation-major, in blocks of rounds
lo=0
while [ $lo -le $R_HI ]; do
  hi=$((lo + BLOCK - 1)); [ $hi -gt $R_HI ] && hi=$R_HI
  run_step "grid_r${lo}-${hi}" $PY -B code/run_q2.py grid --rounds "$lo-$hi" --jobs "$JOBS" --drop-sites "$DS" --drop-amps "$DA" \
    || finish 15 "grid block $lo-$hi failed"
  if [ -e status/STOP_AFTER_BLOCK ]; then
    echo "graceful stop after rounds 0-$hi $(utc)" > status/STOPPED
    break
  fi
  lo=$((hi + 1))
  [ $lo -le $R_HI ] && sleep $SLEEP
done

# 4. evaluation (outcomes -> chance rates -> P1-P5, EEG default, per-head directions, descriptive summaries)
if [ "${Q2_SKIP_EVAL:-0}" != "1" ]; then
  sleep 5
  run_step evaluate $PY -B code/evaluate_q2.py all --drop-sites "$DS" --drop-amps "$DA" || finish 16 "evaluation failed"
fi
rm -f status/RUNNING_ALL
finish 0 "complete"
