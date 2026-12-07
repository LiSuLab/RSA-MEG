#!/bin/bash
# W-C job wrapper for the trans-py312 interpreter (read-only use: -B, offline, every cache under real/models/hf_tmp/).
# Same contract as launch.sh: nice -n 10, BLAS/OMP threads = 1 (torch threads set by the script, default 1), logs/JOB.log,
# ps snapshots, status/RUNNING_JOB.json then DONE_/FAILED_JOB.json. Never signals other processes.
set -u
R=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03
V=$R/revision_20261204_v3
JOB=$1; shift
SCRIPT=$1; shift
PY=/opt/anaconda3/envs/trans-py312/bin/python
H=$V/real/models/hf_tmp
mkdir -p "$H"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME=$H HF_HUB_CACHE=$H/hub TRANSFORMERS_CACHE=$H/transformers \
       XDG_CACHE_HOME=$H/xdg TORCH_HOME=$H/torch TORCHINDUCTOR_CACHE_DIR=$H/inductor TRITON_CACHE_DIR=$H/triton MPLCONFIGDIR=$H/mpl \
       PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
cd "$R" || exit 1
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$V/logs/ps_before_$JOB.txt"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
CMD="nice -n 10 $PY -B revision_20261204_v3/real/code/$SCRIPT $*"
printf '{"job":"%s","pid":%s,"start":"%s","command":"%s"}\n' "$JOB" "$$" "$START" "$CMD" > "$V/status/RUNNING_$JOB.json"
/usr/bin/time -l nice -n 10 $PY -B "revision_20261204_v3/real/code/$SCRIPT" "$@" > "$V/logs/$JOB.log" 2>&1
RC=$?
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ps -axo pid,ppid,user,nice,%cpu,rss,etime,command > "$V/logs/ps_after_$JOB.txt"
KIND=DONE; [ $RC -ne 0 ] && KIND=FAILED
WALL=$(grep -E ' real ' "$V/logs/$JOB.log" | tail -1 | awk '{print $1}')
RSS=$(grep -E 'maximum resident set size' "$V/logs/$JOB.log" | tail -1 | awk '{print $1}')
printf '{"job":"%s","pid":%s,"start":"%s","end":"%s","exit_code":%s,"wall_s":"%s","max_rss_bytes":"%s","command":"%s"}\n' \
  "$JOB" "$$" "$START" "$END" "$RC" "$WALL" "$RSS" "$CMD" > "$V/status/${KIND}_$JOB.json"
rm -f "$V/status/RUNNING_$JOB.json"
exit $RC
