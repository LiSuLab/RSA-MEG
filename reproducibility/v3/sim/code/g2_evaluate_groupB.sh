#!/bin/bash
# G2 EVALUATION with the Group B fixes (REVIEW_SIM_G1 B1-B11; replaces g2_evaluate.sh once S-SIM has passed Group B).
# Preconditions, all checked here:
#   - SSIM_GROUP_B_PASS=1, set only after the orchestrator relays S-SIM's Group B pass;
#   - the G2 simulation driver finished with exit code 0 (status/DONE_sim_G2_driver.json) and no W-B G2 job is running
#     (launch condition L3: one driver at a time); both threshold steps are therefore done (L1);
#   - the frozen G2 code and config are unchanged (run_sim.check_g2_freeze).
# Order per modality: manifests (B10) -> outcomes (B2, B5, B6) -> summary (B3, B6) -> contrasts (B4) -> sensor (B1)
#   -> PSF band (B8) -> two-source overlap report (B2) -> Fig 2c (B6) / Fig 2d (B11) exports -> Q2 (B9); then H_Q1 (B5-B7).
# Each step runs through run_job.sh (nice 10, single-thread BLAS, ps snapshots, RUNNING/DONE status files); any failing
# step stops the script. Launch:  cd $R/revision_20261204_v3/sim/code && SSIM_GROUP_B_PASS=1 nohup ./g2_evaluate_groupB.sh > /dev/null 2>&1 &
set -e
cd "$(dirname "$0")"
V3=$(cd ../.. && pwd)
if [ "${SSIM_GROUP_B_PASS:-0}" != "1" ]; then
  echo "refusing to run: Group B not yet confirmed by S-SIM (set SSIM_GROUP_B_PASS=1 only after the orchestrator relays it)"; exit 4
fi
if ! grep -q '"exit_code": 0' "$V3/status/DONE_sim_G2_driver.json" 2>/dev/null; then
  echo "refusing to run: the G2 simulation driver has not finished with exit code 0 (status/DONE_sim_G2_driver.json)"; exit 5
fi
if ls "$V3"/status/RUNNING_sim_G2* >/dev/null 2>&1; then
  echo "refusing to run: a W-B G2 job is still running ($(ls "$V3"/status/RUNNING_sim_G2*))"; exit 6
fi
../../../venv/bin/python -B -c "import run_sim; run_sim.check_g2_freeze(); print('G2 freeze check OK')"
for MOD in meg eeg; do
  ./run_job.sh G2B_manifest_${MOD} 0.2 evaluate_groupB.py manifest --modality ${MOD}
  ./run_job.sh G2B_outcomes_${MOD} 2 evaluate_groupB.py outcomes --modality ${MOD}
  ./run_job.sh G2B_summary_${MOD} 0.5 evaluate_groupB.py summary --modality ${MOD}
  ./run_job.sh G2B_contrasts_${MOD} 0.5 evaluate_groupB.py contrasts --modality ${MOD}
  ./run_job.sh G2B_sensor_${MOD} 0.2 evaluate_groupB.py sensor --modality ${MOD}
  ./run_job.sh G2B_psf_${MOD} 0.1 evaluate_groupB.py psf --modality ${MOD}
  ./run_job.sh G2B_twosource_${MOD} 0.1 evaluate_groupB.py twosource --modality ${MOD}
  ./run_job.sh G2B_fig2c_${MOD} 0.1 evaluate_groupB.py fig2c --modality ${MOD}
  ./run_job.sh G2B_fig2d_${MOD} 0.2 evaluate_groupB.py fig2d --modality ${MOD}
  ./run_job.sh G2B_q2_${MOD} 0.5 q2_pareto_groupB.py --modality ${MOD}
done
./run_job.sh G2B_hq1 0.1 hq1_verdict_groupB.py
