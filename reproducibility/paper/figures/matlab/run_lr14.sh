#!/bin/sh
# run_lr14.sh (EXEC-FIG, lead ruling 14): re-run prep_fig1.py, fig1.py, fig3.py, fig4.py, figS10.py one after another
# with EXEC-FIGD's $F/code/run.sh (venv python, nice 10, -I -B); status in $M/status, chain log in $M/logs.
M=${RSA_MEEG_ROOT:?}/revision_20261204_v3/figures/matlab_v4
F=${RSA_MEEG_ROOT:?}/revision_20261204_v3/figures/v4
date -u +%FT%TZ > "$M/status/RUNNING_lr14"
rm -f "$M/status/DONE_lr14"
rc_all=0
for s in prep_fig1.py fig1.py fig3.py fig4.py figS10.py; do
  /bin/bash "$F/code/run.sh" "$s" >> "$M/logs/lr14_chain.log" 2>&1
  rc=$?
  echo "$s rc=$rc $(date -u +%FT%TZ)" >> "$M/logs/lr14_chain.log"
  if [ $rc -ne 0 ]; then rc_all=$rc; break; fi
done
{ echo "$rc_all"; date -u +%FT%TZ; } > "$M/status/DONE_lr14"
rm -f "$M/status/RUNNING_lr14"
