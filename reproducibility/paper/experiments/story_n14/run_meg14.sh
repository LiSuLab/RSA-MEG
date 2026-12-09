#!/bin/bash
# real_meg14 driver (EXEC-PIPE). Usage: nohup real_meg14/code/run_meg14.sh STAGE > real_meg14/logs/driver_STAGE.log 2>&1 &
#   1  re-extract E6, E7 epochs (epochs_v3.py, frozen; MEG + EEG arrays, overlap correction)
#   2  per listener E6, E7: run_subject, sensor_extras, common_metric --type grad, Exp C c16_subject
#   3  group: group_real sections sensor sensor_sl fig3b fusion c4 source srcregr; example_participant; theory_models (plan v2);
#      Exp C c16_group
# At most 4 jobs at once (xargs -P 4), each through launch_meg14.sh. Never signals any process.
set -u
R=${RSA_MEEG_ROOT:?}
V=$R/revision_20261204_v3
N=$V/real_meg14
C=$V/real/code
Q=$V/real/q2mod/code
L=$N/code/launch_meg14.sh
STAGE=$1
need() { for j in "$@"; do [ -e "$N/status/DONE_$j.json" ] || { echo "precondition missing: DONE_$j.json"; exit 2; }; done; }
JOBS=$N/qc/stage${STAGE}_jobs.txt
: > "$JOBS"
case $STAGE in
1) for s in E6 E7; do echo "v1 m14_epochs_$s $C/epochs_v3.py $s" >> "$JOBS"; done ;;
2) need m14_epochs_E6 m14_epochs_E7
   for s in E6 E7; do echo "v1 m14_cm_grad_$s $C/common_metric.py $s --type grad" >> "$JOBS"; done
   for s in E6 E7; do echo "v1 m14_sensor_$s $C/run_subject.py $s" >> "$JOBS"; done
   for s in E6 E7; do echo "v1 m14_sensorextras_$s $C/sensor_extras.py $s" >> "$JOBS"; done ;;
2b) need m14_sensor_E6 m14_sensor_E7
   for s in E6 E7; do echo "q2 m14_c16_$s $Q/c16_subject.py $s" >> "$JOBS"; done ;;
3) need m14_cm_grad_E6 m14_cm_grad_E7 m14_sensor_E6 m14_sensor_E7 m14_sensorextras_E6 m14_sensorextras_E7 m14_c16_E6 m14_c16_E7
   for sec in sensor sensor_sl fig3b fusion c4 source srcregr; do echo "v1 m14_group_$sec $C/group_real.py --section $sec" >> "$JOBS"; done
   echo "v1 m14_example $C/example_participant.py" >> "$JOBS"
   echo "v2 m14_theory_models $C/theory_models.py" >> "$JOBS"
   echo "q2 m14_c16_group $Q/c16_group.py" >> "$JOBS" ;;
*) echo "unknown stage"; exit 1 ;;
esac
echo "stage $STAGE: $(wc -l < "$JOBS") jobs, start $(date -u +%FT%TZ)"
xargs -P 4 -L 1 "$L" < "$JOBS"
echo "stage $STAGE finished $(date -u +%FT%TZ); FAILED: $(ls $N/status | grep -c '^FAILED_')"
