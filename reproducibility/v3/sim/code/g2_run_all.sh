#!/bin/bash
# G2 SIMULATION ONLY (FIX-A5): nulls -> thresholds (with the spec 3.4 stop rule) -> grid -> two-source.
# Run only after the orchestrator relays S-SIM's confirmation of the Group A fixes. Evaluation is g2_evaluate.sh.
# Sequential; each step <= 12 workers; resumable (existing outputs are skipped); any failing step stops the script.
# Launch:  cd $R/revision_20261204_v3/sim/code && nohup ./g2_run_all.sh > /dev/null 2>&1 &
set -e
cd "$(dirname "$0")"
J=${JOBS:-12}
for MOD in meg eeg; do
  ./run_job.sh G2_null_${MOD} 8 run_sim.py null --modality ${MOD} --n 1000 --jobs ${J}
  set +e
  ./run_job.sh G2_thresholds_${MOD} 0.2 evaluate.py thresholds --modality ${MOD} --require-fwer
  RC=$?
  set -e
  if [ ${RC} -eq 3 ]; then
    # spec 3.4 stop rule (DV-B11a): 500 further calibration nulls (n1000-1499) + 500 fresh validation nulls (n1500-1999),
    # restricted to the gate keys that failed in round 1 (maxima only); only those keys are recalibrated / re-validated
    ./run_job.sh G2_null_${MOD}_round2 1 run_sim.py null --modality ${MOD} --start 1000 --n 1000 --jobs ${J} --round2-failed
    ./run_job.sh G2_thresholds_${MOD}_round2 0.2 evaluate.py thresholds --modality ${MOD} --round 2
  elif [ ${RC} -ne 0 ]; then
    exit ${RC}
  fi
done
for MOD in meg eeg; do
  ./run_job.sh G2_grid_${MOD} 8 run_sim.py grid --modality ${MOD} --jobs ${J}
  ./run_job.sh G2_twosource_${MOD} 0.5 run_sim.py two-source --modality ${MOD} --jobs ${J}
done
