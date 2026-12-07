#!/bin/bash
# W-C G2 driver. NOT to be run before G2 approval.
# Usage:  nohup real/code/run_g2.sh STAGE > logs/g2_driver_STAGE.log 2>&1 &
#   STAGE 1  epochs (+ overlap correction, MEG/EEG source projection) for every cohort member
#   STAGE 2  per-participant sensor RSA (run_subject), Fig 3b common metric, sensor extras (evoked, sensor searchlight),
#            MEG source ROI + CTF + C4 searchlight + source regression map, EEG source ROI
#   STAGE 3  group statistics (sensor, source, c4, srcregr, sensor_sl, fig3b, fusion), C2/C6 example arrays, EEG-isotropic diagnostic
#   STAGE 4  C8 leakage predictions + C8 group comparison (BLOCKED until W-B freezes the generator/SNR; see DESIGN_REAL.md)
# Every job runs through real/code/launch.sh (nice -n 10, 1 BLAS/OMP thread, logs/, status/ RUNNING/DONE/FAILED,
# ps snapshots). At most 6 jobs run at once (xargs -P 6). Outputs are checkpointed: a finished participant file is
# skipped on re-run (run_subject/run_source skip existing outputs; c8 skips existing realisations).
set -u
R=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03
V=$R/revision_20261204_v3
L=$V/real/code/launch.sh
P=${G2_WORKERS:-6}  # <= 6 (W-C budget); DV-C12: 4 while the D8 model builds run
STAGE=$1
cd "$R" || exit 1
PY=$R/venv/bin/python
cohort() { $PY -c "import json;c=json.load(open('$V/real/code/config_real.json'));print(' '.join(c['cohorts']['$1']))"; }
MEG_SENSOR=$(cohort meg_sensor); MEG_SOURCE=$(cohort meg_source); EEG_SENSOR=$(cohort eeg_sensor); EEG_SOURCE=$(cohort eeg_source)
ALL=$(printf '%s\n' $MEG_SENSOR $EEG_SENSOR | sort -u -V)
# C8 regions (config c8.hypotheses) and C8 models (MODELS_FROZEN.json -> analysis_plan, via model_layer): no model name here
c8list() { $PY -c "import sys;sys.path.insert(0,'$V/real/code');from common import load_config;c=load_config()['c8'];print(' '.join(c['$1']))"; }
C8_HYPS=$(c8list hypotheses); C8_MODELS=$(c8list models)
in_list() { case " $2 " in *" $1 "*) return 0;; *) return 1;; esac; }
# DRYRUN=1 lists jobs without checking preconditions; DRYRUN=1 CHECK_PRECONDITIONS=1 also checks them (unit test FIX-8).
# C8_APPROVAL_FILE overrides the approval-file path in dry runs only (unit test); a real run always uses the qc file.
APPROVAL=$V/real/qc/C8_GENERATOR_AND_SNR_APPROVED
[ "${DRYRUN:-0}" = 1 ] && [ -n "${C8_APPROVAL_FILE:-}" ] && APPROVAL=$C8_APPROVAL_FILE
need_done() { [ "${DRYRUN:-0}" = 1 ] && [ "${CHECK_PRECONDITIONS:-0}" != 1 ] && return 0; for j in "$@"; do [ -e "$V/status/DONE_$j.json" ] || { echo "precondition missing: DONE_$j.json"; exit 2; }; done; }
JOBS=$V/real/qc/g2_stage${STAGE}_jobs${DRYRUN:+_dryrun}.txt
: > "$JOBS"
case $STAGE in
1)
  for s in $ALL; do
    f=""; in_list $s "$MEG_SOURCE" && f="$f --source"; in_list $s "$EEG_SOURCE" && f="$f --eeg-source"
    echo "g2_epochs_$s epochs_v3.py $s$f" >> "$JOBS"
  done ;;
2)
  for s in $ALL; do need_done g2_epochs_$s; done
  # longest jobs first (Fig 3b common metric: 1000 permutations per participant and sensor type)
  for s in $MEG_SENSOR; do echo "g2_cm_grad_$s common_metric.py $s --type grad" >> "$JOBS"; done
  for s in $EEG_SENSOR; do echo "g2_cm_eeg_$s common_metric.py $s --type eeg" >> "$JOBS"; done
  for s in $MEG_SOURCE; do echo "g2_megsource_$s run_source.py $s --modality meg" >> "$JOBS"; done
  for s in $ALL; do echo "g2_sensor_$s run_subject.py $s" >> "$JOBS"; done
  for s in $ALL; do echo "g2_sensorextras_$s sensor_extras.py $s" >> "$JOBS"; done
  for s in $EEG_SOURCE; do echo "g2_eegsource_$s run_source.py $s --modality eeg" >> "$JOBS"; done ;;
3)
  for s in $ALL; do need_done g2_sensor_$s g2_sensorextras_$s; done
  for s in $MEG_SENSOR; do need_done g2_cm_grad_$s; done
  for s in $EEG_SENSOR; do need_done g2_cm_eeg_$s; done
  for s in $MEG_SOURCE; do need_done g2_megsource_$s; done
  for s in $EEG_SOURCE; do need_done g2_eegsource_$s; done
  for sec in sensor source c4 srcregr sensor_sl fig3b fusion; do echo "g2_group_$sec group_real.py --section $sec" >> "$JOBS"; done
  printf '%s\n' "g2_example example_participant.py" "g2_eeg_iso_diag eeg_iso_diagnostic.py" >> "$JOBS" ;;
4)
  [ -e "$APPROVAL" ] || { echo "C8 blocked: W-B generator/SNR not frozen (create real/qc/C8_GENERATOR_AND_SNR_APPROVED after updating config c8 and closing DV-C3)"; exit 3; }
  for s in $MEG_SOURCE; do need_done g2_megsource_$s; done
  for s in $MEG_SOURCE; do for h in $C8_HYPS; do for m in $C8_MODELS; do
    echo "g2_c8_${s}_${h}_${m} c8_leakage.py $s --hyp $h --models $m" >> "$JOBS"; done; done; done ;;
5)
  [ -e "$APPROVAL" ] || { echo "C8 blocked (see stage 4)"; exit 3; }
  [ -n "$C8_MODELS" ] && [ -n "$C8_HYPS" ] || { echo "no C8 models/regions in the plan in force"; exit 2; }
  for s in $MEG_SOURCE; do for h in $C8_HYPS; do for m in $C8_MODELS; do need_done g2_c8_${s}_${h}_${m}; done; done; done  # FIX-8
  echo "g2_group_c8 group_real.py --section c8" >> "$JOBS" ;;
*) echo "unknown stage"; exit 1 ;;
esac
echo "stage $STAGE: $(wc -l < "$JOBS") jobs, $P workers, start $(date -u +%FT%TZ)"
if [ "${DRYRUN:-0}" = 1 ]; then cat "$JOBS"; exit 0; fi
xargs -P $P -L 1 "$L" < "$JOBS"
echo "stage $STAGE finished $(date -u +%FT%TZ); FAILED: $(ls $V/status | grep -c '^FAILED_g2_')"
