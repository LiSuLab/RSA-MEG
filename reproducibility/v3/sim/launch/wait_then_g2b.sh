#!/bin/bash
# Orchestrator waiter (2026-12-04 ~18:55Z). S-SIM granted SSIM_GROUP_B_PASS (REVIEW_SIM_groupB.md §7).
# Waits for the G2 driver to finish, then launches ONLY g2_evaluate_groupB.sh (never g2_evaluate.sh).
# If the driver ends with a non-zero exit code (e.g. the FWER gate is not met), it launches nothing and records that.
V3=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3
ST=$V3/status; LOG=$V3/logs/g2b_waiter.log
echo "{\"job\":\"g2b_waiter\",\"pid\":$$,\"start_utc\":\"$(date -u +%FT%TZ)\"}" > $ST/RUNNING_g2b_waiter.json
while [ ! -f $ST/DONE_sim_G2_driver.json ]; do sleep 600; done
sleep 120
echo "$(date -u +%FT%TZ) driver DONE: $(cat $ST/DONE_sim_G2_driver.json)" >> $LOG
if grep -q "\"exit_code\": 0" $ST/DONE_sim_G2_driver.json; then
  cd $V3/sim/code && SSIM_GROUP_B_PASS=1 ./g2_evaluate_groupB.sh >> $LOG 2>&1; RC=$?
else
  RC=99; echo "$(date -u +%FT%TZ) driver exit code non-zero: g2_evaluate_groupB.sh NOT launched" >> $LOG
fi
rm -f $ST/RUNNING_g2b_waiter.json
echo "{\"job\":\"g2b_waiter\",\"end_utc\":\"$(date -u +%FT%TZ)\",\"exit_code\":$RC,\"log\":\"$LOG\"}" > $ST/DONE_g2b_waiter.json
