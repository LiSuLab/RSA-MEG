#!/bin/bash
# setup_m14.sh -- EXEC-PIPE 2026-12-09: creates the N = 14 figure folders (new folders only; APFS clones of the v4
# panels, maps and MATLAB code), removes the two stale example items from the Fig 1 panel clone, and writes the copies.
set -eu
R=${RSA_MEEG_ROOT:?}
V=$R/revision_20261204_v3
F4=$V/figures/v4
M=$V/figures/matlab_v4
K=$V/figures/chk_fig
for d in "$F4/panels_m14" "$F4/maps_m14" "$F4/out_m14" "$M/code_m14" "$M/work_m14" "$M/out_m14" "$K/out_m14" "$K/code_m14"; do
  [ ! -e "$d" ] || { echo "exists already: $d"; exit 3; }
done
[ -d "$F4/code_m14" ] || { echo "upload code_m14 first"; exit 3; }
cp -c -R "$F4/panels" "$F4/panels_m14"
cp -c -R "$F4/maps" "$F4/maps_m14"
cp -c -R "$M/code" "$M/code_m14"
mkdir -p "$F4/out_m14" "$F4/logs_m14" "$M/work_m14" "$M/out_m14" "$M/logs_m14" "$K/out_m14" "$K/code_m14"
$R/venv/bin/python -I -B - <<'PY'
import shutil
from pathlib import Path
P = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3/figures/v4/panels_m14/Fig1"))
assert P.is_dir() and P.parent.name == "panels_m14"
f = P / "C2C6_example_E13.npz"
assert f.is_file(); f.unlink()
d = P / "validate_E9"
assert d.is_dir() and d.parent == P; shutil.rmtree(d)
print("removed from the clone:", f.name, d.name)
PY
$R/venv/bin/python -I -B "$F4/code_m14/make_m14_copies.py" "$V"
ls "$F4/code_m14" "$K/code_m14"
