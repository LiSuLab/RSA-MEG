#!/bin/bash
# run_m14_chain.sh -- EXEC-PIPE 2026-12-09, figure stage of the E6/E7 MEG extension (N = 14). Usage:
#   STAGE=pre  run_m14_chain.sh   exporter, MATLAB Fig 1d / Fig 4c, figure checkers, prep_fig1, example participant
#   STAGE=figs REG=<md5> run_m14_chain.sh   renders the figures (REG = the R5 registry md5, or PENDING_R5)
#   FROM=<step> resumes a stage at that step (earlier steps are skipped and logged as SKIP)
# nice 10, 2 BLAS threads, one log per step in figures/v4/logs_m14; stops at the first failing step and writes
# logs_m14/DONE_<STAGE>.json either way. Starts no background process and never signals any process.
set -u
R=${RSA_MEEG_ROOT:?}
V=$R/revision_20261204_v3
F4=$V/figures/v4
C=$F4/code_m14
MC=$V/figures/matlab_v4/code_m14
K=$V/figures/chk_fig
N=$V/real_meg14
L=$F4/logs_m14
STAGE=${STAGE:?}
REG=${REG:-PENDING_R5}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
PY="nice -n 10 $R/venv/bin/python -I -B"
mkdir -p "$L"
rm -f "$L/DONE_$STAGE.json"
finish() { printf '{"stage":"%s","rc":%s,"last_step":"%s","utc":"%s"}\n' "$STAGE" "$1" "$2" "$(date -u +%FT%TZ)" > "$L/DONE_$STAGE.json"; exit "$1"; }
FROM=${FROM:-}
SKIP=0; [ -n "$FROM" ] && SKIP=1
step() { local name=$1; shift; if [ $SKIP -eq 1 ]; then [ "$name" = "$FROM" ] && SKIP=0; fi
         if [ $SKIP -eq 1 ]; then echo "$(date -u +%FT%TZ) SKIP $name (FROM=$FROM)"; return 0; fi
         echo "$(date -u +%FT%TZ) START $name"; "$@" > "$L/$name.log" 2>&1; local rc=$?
         echo "$(date -u +%FT%TZ) END $name rc=$rc"; [ $rc -eq 0 ] || finish $rc "$name"; LAST=$name; }
mat() { ( cd "$MC" && nice -n 10 ${MATLAB:-matlab} -batch "$1" ); }
LAST=none
case $STAGE in
pre)
  step export      $PY "$C/export_inputs_m14.py"
  step m_fig1d_proto mat fig1d_proto
  step m_fig4c_proto mat fig4c_proto
  step m_v4_fig1d  mat v4_fig1d
  step m_v4_fig4c  mat v4_fig4c
  step chk_maxwell $PY "$K/code_m14/chk_maxwell_m14.py"
  step chk_fig1d   $PY "$K/code_m14/chk_fig1d_m14.py"
  step chk_fig4c   $PY "$K/code_m14/chk_fig4c_m14.py"
  step chk_fig4c_midline $PY "$K/code/chk_fig4c_midline.py" "$K/out_m14/chk_fig4c_values.npz" "$K/out_m14/chk_fig4c_midline.json"
  step prep_fig1   $PY "$C/run_m14.py" v4 "$C/prep_fig1_m14.py"
  W=$($R/venv/bin/python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['winner'])" "$F4/panels_m14/Fig1/dvc18_example_listener.json")
  echo "DV-C18 winner: $W"
  export WC_MODELS_FROZEN=$V/real/models/pinned/MODELS_FROZEN_plan_v1.json
  mkdir -p "$F4/panels_m14/Fig1/validate_E9_m14"
  export M14_TAG=E9
  step example_E9 $PY "$C/run_m14.py" example "$F4/panels_m14/Fig1/example_participant_copy.py" --subject E9 --out-dir "$F4/panels_m14/Fig1/validate_E9_m14"
  step validate_E9 $PY "$C/compare_example_m14.py" "$F4/panels_m14/Fig1/validate_E9_m14/C2C6_example_E9.npz" "$N/results/C2C6_example_E9.npz" "$F4/panels_m14/Fig1/validate_E9_m14/compare.json"
  export M14_TAG=$W
  step example_$W $PY "$C/run_m14.py" example "$F4/panels_m14/Fig1/example_participant_copy.py" --subject "$W" --out-dir "$F4/panels_m14/Fig1"
  unset WC_MODELS_FROZEN M14_TAG
  ;;
figs)
  for s in fig1 fig3 fig4 fig5 fig6 figS10 figS11 figS12; do
    step "$s" $PY "$C/run_m14.py" v4 "$C/${s}_m14.py" --registry-md5 "$REG"
  done
  step figS1 $PY "$C/run_m14.py" v3 "$C/figS1_m14.py"
  step figS6 $PY "$C/run_m14.py" v3 "$V/figures/code/figS6.py"
  ;;
*) echo "unknown STAGE"; exit 2 ;;
esac
finish 0 "$LAST"
