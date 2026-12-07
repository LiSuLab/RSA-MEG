#!/bin/bash
# G1 only: smoke tests and code-path tests of the evaluation scripts on pilot / timing / smoke data.
set -e
cd "$(dirname "$0")"
V3=$(cd ../.. && pwd)
S=$V3/sim
[ -f $S/pilot/smoke/meg_twosource_r000.npz ] || ./run_job.sh G1_twosource_smoke 0.05 run_sim.py one --json "{\"kind\": \"two_source\", \"modality\": \"meg\", \"r\": 0, \"cell_key\": \"smoke_meg_twosource\", \"kernels\": [\"MNE\"], \"signflip\": true, \"out\": \"$S/pilot/smoke/meg_twosource_r000.npz\"}"
./run_job.sh G1_smoke_tests 0.2 smoke_tests.py
# test A: realistic thresholds (200 pilot nulls, MEG MNE U1/M2) on the verification, smoke and two-source groups
./run_job.sh G1_evaltest_thr 0.02 evaluate.py thresholds --modality meg --test --test-tag pilot
./run_job.sh G1_evaltest_out 0.05 evaluate.py outcomes --modality meg --test --test-tag pilot --files $S/pilot/verify/*/r*.npz $S/pilot/smoke/meg_*.npz
./run_job.sh G1_evaltest_sum 0.02 evaluate.py summary --modality meg --test --test-tag pilot
./run_job.sh G1_hq1test 0.02 hq1_verdict.py --test --test-tag pilot
# test B: Q2 / misspecification code path (thresholds from ONE null group: code path only, numbers meaningless)
mkdir -p $S/pilot/g1_test_null/meg
ln -sf $S/pilot/timing/meg_null_full.npz $S/pilot/g1_test_null/meg/n0000.npz
./run_job.sh G1_evaltest_thr_q2 0.02 evaluate.py thresholds --modality meg --test --test-tag q2path --null-dir $S/pilot/g1_test_null
./run_job.sh G1_evaltest_out_q2 0.02 evaluate.py outcomes --modality meg --test --test-tag q2path --files $S/pilot/timing/meg_signal_q2_misspec.npz $S/pilot/timing/meg_signal_plain.npz $S/pilot/timing/meg_signal_rep2.npz
./run_job.sh G1_q2test 0.02 q2_pareto.py --modality meg --test --test-tag q2path
