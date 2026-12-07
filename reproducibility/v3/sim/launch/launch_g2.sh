#!/bin/bash
# W-B G2 launcher (not part of the frozen code): driver-level status + ps snapshots around g2_run_all.sh.
V3=/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3
cd $V3/sim/code
ps -Ao pid,ppid,user,lstart,%cpu,rss,command > $V3/logs/ps_before_sim_G2_driver.txt
cat > $V3/status/RUNNING_sim_G2_driver.json <<J
{"job": "sim_G2_driver", "pid": $$, "start_utc": "$(date -u +%FT%TZ)", "command": "g2_run_all.sh", "expected_duration_h": 28.2, "host": "$(hostname)", "log": "$V3/logs/sim_G2_driver.log", "g2_freeze_md5": "$(md5 -q $V3/sim/results/G2_FREEZE.json)", "config_md5": "$(md5 -q sim_config.json)", "evaluate_py_md5": "$(md5 -q evaluate.py)"}
J
echo "$(date -u +%FT%TZ) G2 driver start load=$(sysctl -n vm.loadavg) $(memory_pressure | tail -1)" >> $V3/logs/sim_G2_driver.log
./g2_run_all.sh >> $V3/logs/sim_G2_driver.log 2>&1
RC=$?
ps -Ao pid,ppid,user,lstart,%cpu,rss,command > $V3/logs/ps_after_sim_G2_driver.txt
cat > $V3/status/DONE_sim_G2_driver.json <<J
{"job": "sim_G2_driver", "end_utc": "$(date -u +%FT%TZ)", "exit_code": $RC, "log": "$V3/logs/sim_G2_driver.log"}
J
rm -f $V3/status/RUNNING_sim_G2_driver.json
exit $RC
