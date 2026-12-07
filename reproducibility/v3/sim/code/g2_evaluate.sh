#!/bin/bash
# G2 EVALUATION (FIX-A5). Run only after S-SIM has re-checked the Group B fixes (REVIEW_SIM_G1 §7) and the
# orchestrator has relayed it: set SSIM_GROUP_B_PASS=1. Group B steps (contrasts, sensor detection, PSF band, Q2 main
# effects, Fig 2d export, manifests) are added to this script when they are implemented.
set -e
cd "$(dirname "$0")"
if [ "${SSIM_GROUP_B_PASS:-0}" != "1" ]; then
  echo "refusing to run: Group B not yet confirmed by S-SIM (set SSIM_GROUP_B_PASS=1 only after the orchestrator relays it)"; exit 4
fi
for MOD in meg eeg; do
  ./run_job.sh G2_outcomes_${MOD} 1 evaluate.py outcomes --modality ${MOD}
  ./run_job.sh G2_summary_${MOD} 0.5 evaluate.py summary --modality ${MOD}
  ./run_job.sh G2_q2_${MOD} 0.5 q2_pareto.py --modality ${MOD}
done
./run_job.sh G2_hq1 0.1 hq1_verdict.py
