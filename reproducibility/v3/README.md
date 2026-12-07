# Reproducibility files: code, frozen models and result files

This folder holds the code, the frozen model files and the result files behind the numbers and figures of the paper. It has four parts:

- `sim/`: the simulation of virtual participant groups and its evaluation;
- `real/`: the analysis of the story-listening MEG and EEG recordings;
- `figures/`: one script per figure, and the rendered figures;
- `numbers/`: the code that turns result files into the numbers printed in the paper.

Every code, model and result file is a byte-identical copy of the file that was run or read; `STAGING_MANIFEST.json` gives the md5 of each source and of each copy. The frozen model file `real/models/models_frozen_v2.npz` has md5 `df8709c5b21a8166a01625319945e423`, as listed in the Supplementary Methods. The two simulation outcome tables are stored gzip-compressed; see "Compressed files".

## Layout

```
sim/
  code/            simulation code: simlib/ package, run_sim.py, evaluation scripts, sim_config.json
  launch/          launch scripts for the simulation runs and their evaluation
  results/         simulation result files
  qc/ssim_g3/      second-pass checks and digests of the simulation outputs: scripts and their JSON output
real/
  code/            story-data code, tests/ and config_real.json (every analysis parameter)
  models/          frozen model RDMs, analysis plans, token table, model features (d8/), HuBERT config files
  results/         per-participant (subjects/, theory/), group (group/) and inventory result files
  qc/              pipeline facts and diagnostics read by the number scripts, with their producer scripts
figures/
  code/            fig1.py ... fig6.py, figS1.py ... figS7.py, the helpers figlib.py and schematics.py,
                   and contact_sheet.py
  inputs/          read-only copies of the design file and the fact files the figures read
  out/             each figure as PDF and PNG, with <stem>.provenance.json and <stem>.caption_facts.json
numbers/
  local_integrity/ config_A.json (design values) and code/ (lint_literals.py, _common.py)
  manuscript/      derive_*.py scripts and the derived JSON files they write; the Supplementary Table 7 builder and its JSON
  results_remote/  cohort and pipeline records read by the number scripts (cohort_upstream/, sim_qc/)
README.md          this file
SHA256SUMS.txt     sha256 of every other file in this folder
STAGING_MANIFEST.json  source, md5 and reason for inclusion of every file
```

## Environment

- Python 3.13.9, NumPy 2.3.3, SciPy 1.16.2, MNE-Python 1.10.2, scikit-learn 1.7.2 and joblib 1.5.2: simulation and story-data analysis.
- Python 3.9.6, standard library only: the number scripts in `numbers/` (`derive_*.py`, `build_table_s1.py`, `lint_literals.py`).
- PyTorch 2.13.0 and Transformers 5.12.1: model-feature extraction (`real/code/d8_extract_hubert.py`, `real/code/d8_extract_llm.py`). These two scripts run through `real/code/launch_trans.sh`, which uses its own interpreter (variable `PY`) and works offline.
- Matplotlib 3.10.6 and nibabel 5.3.2: figures.

Most result files carry provenance fields: the script and its md5, the md5 of each input, start and end times, the host and the software versions.

## Data

The recordings come from the Kymata Soto Language Dataset, https://doi.org/10.17605/OSF.IO/QDZGH, licensed CC BY 4.0 (Yang et al. 2026, Scientific Data 13:254). Participants are named by the dataset's own IDs, E1 to E20. This folder holds no recordings: the code reads them, and the files built from them, from folders under the root set in `real/code/config_real.json` and `sim/code/sim_config.json` (see "Paths").

The analysis starts from preprocessed recordings, head models and forward and inverse operators built from the dataset. Their settings and checksums are in `numbers/results_remote/cohort_upstream/`: preprocessing and signal-space-separation (Maxwell filter) settings, the operator manifest (`stage1_cohort_operators_manifest.csv`) and the audit files of the 21 audited run operators (`operator_audits/`).

## Paths

The code ran on one machine and holds that machine's absolute root. To re-run elsewhere, set your own root in:

- `R` in `sim/code/run_job.sh`, `real/code/launch.sh`, `real/code/launch_trans.sh`, `real/code/run_g2.sh` and `real/code/wc_queue.sh`; `V3` in `sim/launch/*.sh`;
- `R` in `sim/code/sim_config.json`; `root`, `v3` and `real` in `real/code/config_real.json`;
- the root constants and `sys.path` lines at the top of `sim/code/simlib/api.py`, `real/code/c8_wb.py`, `real/code/d8_extract_hubert.py`, `real/code/d8_extract_llm.py` (`BASE` is the folder of the language-model checkpoints), `sim/qc/ssim_g3/*.py`, `real/qc/*.py` and `figures/code/figlib.py` (`ROOT`);
- `ROOT`, `V3` and the `sys.path` lines in `numbers/local_integrity/code/_common.py` and `numbers/manuscript/**/*.py`.

Under the root, the job wrappers expect `venv/` (the Python environment) and `revision_20261204_v3/` holding `sim/`, `real/` and `figures/` as laid out here, plus `logs/` and `status/` for their log and status files.

The number scripts name files relative to a second working folder (`V3` in each script). This table gives the place in this folder for each path prefix:

| Path prefix | Place in this folder |
|---|---|
| `results_remote/sim/` | `sim/results/` |
| `results_remote/sim_qc/` (G2_DIGEST_NUMBERS, PANEL_FACTCHECK) and `results_remote/sim_qc/code/` | `sim/qc/ssim_g3/` |
| `results_remote/sim_qc/METHODS_FACTS_*.json` | `numbers/results_remote/sim_qc/` |
| `results_remote/real/group/` | `real/results/group/` |
| `results_remote/real/results/`, `results_remote/real/models/`, `results_remote/real/qc/` | `real/results/`, `real/models/`, `real/qc/` |
| `results_remote/cohort_upstream/` | `numbers/results_remote/cohort_upstream/` |
| `local_integrity/` | `numbers/local_integrity/` |
| `manuscript/` | `numbers/manuscript/` |
| `figures/` | `figures/` |

## Re-running the pipelines

Every job runs through a wrapper that sets one BLAS/OpenMP thread, runs the script under `nice`, writes `logs/<job>.log`, and writes `status/RUNNING_<job>.json` and then `status/DONE_<job>.json` (or `FAILED_<job>.json`) with the exit code. Finished outputs are skipped on a re-run. Besides the result files in this folder, the pipelines write caches, raw realisations and logs, which a re-run recreates.

### Simulation (`sim/`)

Wrapper: `sim/code/run_job.sh JOB EXPECTED_HOURS script.py [args]`. The steps, in the order the result files were written:

1. `build_cache.py fsbase`, then `build_cache.py subject`, then `build_cache.py group`: the per-head-model cache (`sim/cache/`, rebuilt by these commands).
2. `b0_inventory.py` writes `results/B0_inventory.json`; `build_empirical_cov.py` writes `results/empirical_cov_build.json`.
3. `run_sim.py pilot-null`, `run_sim.py pilot-signal` and `run_sim.py pilot-verify` write the pilot realisations; `pilot_calibrate.py` (options `--freeze`, `--verify`) writes `pilot_calibration_pass1.json`, `pilot_calibration.json`, `snr_levels.json` and `pilot_verification.json`.
4. `timing_runs.py` writes `timing_measured.json`; `timing.py` writes `compute_plan.json`; `freeze_models.py` writes `models.json`; `sim/code/g1_tests.sh` runs `smoke_tests.py` (writes `smoke_tests.json`) and the code-path tests.
5. `g2_freeze.py` writes `G2_FREEZE.json`, the md5 of the configuration, the code and the frozen inputs. `run_sim.py` checks it before every run.
6. `sim/launch/launch_g2.sh` runs `sim/code/g2_run_all.sh`: null groups, thresholds (`thresholds_<modality>.json`, `thresholds_meg_round1.json`), the signal grid and the two-source arm, for MEG and EEG. The realisations go to `sim/null/` and `sim/runs/`.
7. `sim/launch/wait_then_g2b.sh` waits for step 6 to finish with exit code 0 and then runs `SSIM_GROUP_B_PASS=1 sim/code/g2_evaluate_groupB.sh`. Per modality it writes the manifests, `outcomes_<modality>.jsonl` with its provenance file, `cell_summary`, `contrasts`, `sensor_detection`, `psf_prediction`, `twosource_overlap`, the `fig2c_*` and `fig2d_*` exports and `q2_pareto`; then `H_Q1_verdict.json`.
8. `sim/qc/ssim_g3/`: `ssim_g3.py` writes `part_*.json`; `ssim_digest.py` writes `G2_DIGEST_NUMBERS.json`; `ssim_factcheck.py` writes `PANEL_FACTCHECK.json`.

### Story data (`real/`)

Wrappers: `real/code/launch.sh JOB script.py [args]` (project environment) and `real/code/launch_trans.sh JOB script.py [args]` (PyTorch and Transformers). `real/code/wc_queue.sh JOBFILE` runs a list of jobs, one per line as `JOB script.py [args]`, or `trans JOB script.py [args]` for `launch_trans.sh`, with at most six at a time. Every analysis parameter is read from `real/code/config_real.json`, including the four cohorts (MEG sensor, MEG source, EEG sensor, EEG source).

1. Models, frozen first: `build_models.py` writes `models/models_frozen.npz`, `models/MODELS_FROZEN.json` and `models/token_table.json` and `.csv`; `freeze_plan.py PLAN.json --reason TEXT` attaches the analysis plan (`models/analysis_plan_v1.json`) to `MODELS_FROZEN.json`.
2. Inventory and checks: `smoke_test.py` writes `results/smoke_E9.json`; `c0_inventory.py` writes `results/C0_inventory.json`; `c0_d7_ir075.py` writes `results/C0_D7_IR075.json`.
3. `real/code/run_g2.sh 1`: epochs for every participant (`epochs_v3.py`, cached in `real/cache/`).
   `real/code/run_g2.sh 2`: per participant, `run_subject.py` (`subjects/E*_sensor`), `common_metric.py --type grad|eeg` (`subjects/E*_commonmetric_*`), `sensor_extras.py` (`subjects/E*_sensorextras`) and `run_source.py --modality meg|eeg` (`subjects/E*_megsource`, `subjects/E*_eegsource`).
   `real/code/run_g2.sh 3`: `group_real.py --section` sensor, source, c4, srcregr, sensor_sl, fig3b and fusion (`results/group/group_*.json` and the map files) and `example_participant.py` (`results/C2C6_example_E9.npz`). Stage 3 also queues one diagnostic script, which is not included (see "Not included").
   Stages 2 and 3 read `real/models/pinned/MODELS_FROZEN_plan_v1.json`, set through the environment variable `WC_MODELS_FROZEN`.
4. Model features, through `launch_trans.sh`: `d8_extract_hubert.py --threads 1`, `d8_extract_llm.py q14 --threads 1` and `d8_extract_llm.py g12 --threads 1` write `models/d8/*_features.json` and `.npz`. Then `d8_freeze_v2.py` (through `launch.sh`) writes `models/models_frozen_v2.npz`, `models/analysis_plan_v2.json`, `models/d8/model_rho_matrix.json` and the updated `models/MODELS_FROZEN.json`.
5. Theory models: `theory_models.py` writes `group/group_theory_models.json`; `theory_source.py SUBJ` for each MEG-source participant writes `theory/E*_theory_megsource_sl`; `theory_c4.py` writes `group/group_theory_c4.json`.
6. Leakage predictions (C8): `c8_wb_seeds.py` writes `real/qc/c8_wb_seed_census.json`; `c8_wb.py SUBJ` for each MEG-source participant writes the realisations to `results/c8_wb/`; `c8_wb_group.py` writes `group/group_c8_wb.json`.
7. Pipeline facts: `real/qc/extract_story_pipeline_facts.py` writes `real/qc/story_pipeline_facts.json`; `real/qc/dvc13_diag_presence.py 200 OUT.json` writes `real/qc/dvc13_diag_presence.json`.
8. Tests: `real/code/tests/`. `test_g2_fixes.py`, `test_model_layer.py` and `compare_refactor_outputs.py` also read earlier code or outputs from `real/superseded/`, which is not included.

### Which script wrote each result file

| Result files | Script |
|---|---|
| `sim/results/B0_inventory.json` | `sim/code/b0_inventory.py` |
| `sim/results/empirical_cov_build.json` | `sim/code/build_empirical_cov.py` |
| `sim/results/pilot_*.json`, `snr_levels.json` | `sim/code/pilot_calibrate.py` |
| `sim/results/timing_measured.json` | `sim/code/timing_runs.py` |
| `sim/results/compute_plan.json` | `sim/code/timing.py` |
| `sim/results/models.json` | `sim/code/freeze_models.py` |
| `sim/results/smoke_tests.json` | `sim/code/smoke_tests.py` |
| `sim/results/G2_FREEZE.json` | `sim/code/g2_freeze.py` |
| `sim/results/thresholds_*.json` | `sim/code/evaluate.py` |
| `sim/results/manifest_*`, `outcomes_*`, `cell_summary_*`, `contrasts_*`, `sensor_detection_*`, `psf_prediction_*`, `twosource_overlap_*`, `fig2c_*`, `fig2d_*` | `sim/code/evaluate_groupB.py` |
| `sim/results/q2_pareto_*.json` | `sim/code/q2_pareto_groupB.py` |
| `sim/results/H_Q1_verdict.json` | `sim/code/hq1_verdict_groupB.py` |
| `sim/qc/ssim_g3/part_*.json` | `sim/qc/ssim_g3/ssim_g3.py` |
| `sim/qc/ssim_g3/G2_DIGEST_NUMBERS.json` | `sim/qc/ssim_g3/ssim_digest.py` |
| `sim/qc/ssim_g3/PANEL_FACTCHECK.json` | `sim/qc/ssim_g3/ssim_factcheck.py` |
| `real/models/models_frozen.npz`, `token_table.*` | `real/code/build_models.py` |
| `real/models/MODELS_FROZEN.json` | `real/code/build_models.py`; the plan is attached by `freeze_plan.py` and extended by `d8_freeze_v2.py` |
| `real/models/d8/C_hubert_features.*` | `real/code/d8_extract_hubert.py` |
| `real/models/d8/D_q14_features.*`, `D_g12_features.*` | `real/code/d8_extract_llm.py` |
| `real/models/models_frozen_v2.npz`, `analysis_plan_v2.json`, `d8/model_rho_matrix.json` | `real/code/d8_freeze_v2.py` |
| `real/results/smoke_E9.json` | `real/code/smoke_test.py` |
| `real/results/C0_inventory.json` | `real/code/c0_inventory.py` |
| `real/results/C0_D7_IR075.json` | `real/code/c0_d7_ir075.py` |
| `real/results/subjects/E*_sensor.*` | `real/code/run_subject.py` |
| `real/results/subjects/E*_commonmetric_*` | `real/code/common_metric.py` |
| `real/results/subjects/E*_sensorextras.*` | `real/code/sensor_extras.py` |
| `real/results/subjects/E*_megsource.*`, `E*_eegsource.*` | `real/code/run_source.py` |
| `real/results/C2C6_example_E9.npz` | `real/code/example_participant.py` |
| `real/results/group/group_{sensor,source,c4,srcregr,sensor_sl,fig3b,fusion}.json` and map files | `real/code/group_real.py` |
| `real/results/theory/E*_theory_megsource_sl.*` | `real/code/theory_source.py` |
| `real/results/group/group_theory_models.json` | `real/code/theory_models.py` |
| `real/results/group/group_theory_c4.json`, `theory_c4_maps.npz` | `real/code/theory_c4.py` |
| `real/results/group/group_c8_wb.json` | `real/code/c8_wb_group.py` |
| `real/qc/c8_wb_seed_census.json` | `real/code/c8_wb_seeds.py` |
| `real/qc/story_pipeline_facts.json` | `real/qc/extract_story_pipeline_facts.py` |
| `real/qc/dvc13_diag_presence.json` | `real/qc/dvc13_diag_presence.py` |

The files in `numbers/results_remote/` are records of the cohort preprocessing (`cohort_upstream/`) and facts extracted read-only from the pipelines' caches, code and result files (`sim_qc/METHODS_FACTS_*.json`); each states its sources and their md5 in its own fields.

## Figures

Each figure is drawn by one script in `figures/code/`. The scripts and their output files carry working labels, and the Supplementary figures are numbered differently in the v3 manuscript:

| Figure in the v3 manuscript | Script | Output stem in `figures/out/` |
|---|---|---|
| Fig. 1 to Fig. 6 | `fig1.py` to `fig6.py` | `Fig1` to `Fig6` |
| Supplementary Fig. 1 | `figS3.py` | `FigS3` |
| Supplementary Fig. 2 | `figS4.py` | `FigS4` |
| Supplementary Fig. 3 | `figS1.py` | `FigS1` |
| Supplementary Fig. 4 | `figS6.py` | `FigS6` |
| Supplementary Fig. 5 | `figS7.py` | `FigS7` |
| Supplementary Fig. 6 | `figS2.py` | `FigS2` |
| Supplementary Fig. 7 | `figS5.py` | `FigS5` |

The code and result files also use working labels for the Supplementary tables and notes: Tables S-lev, P, Y, E, Z, S2, S1 and X are Supplementary Tables 1 to 8, and Notes S1 and X are Supplementary Notes 1 and 2.

`figlib.py` holds the shared style, the file paths and the provenance writer; `schematics.py` draws the schematic panels. Run a script with the project environment, for example `python figures/code/fig2.py`. It reads the result files at run time and writes `figures/out/<stem>.pdf`, `<stem>.png`, `<stem>.provenance.json` (every input with its md5) and `<stem>.caption_facts.json` (every plotted or printed number with its source file and field). `contact_sheet.py` tiles the PNGs into one sheet for a layout check.

The cortical maps (Fig. 2, Fig. 6 and Supplementary Figs. 5 and 6, stems `FigS7` and `FigS2`) also read the fsaverage display files listed under "Other inputs".

## How the numbers in the paper trace to result files

Each number in the paper comes from a result file in this folder, or from a derived JSON file in `numbers/manuscript/` that the `derive_*.py` scripts (and, for Supplementary Table 7, `build_table_s1.py`) compute from those result files. A few values in Supplementary Note 1 and Supplementary Table 7 come from `cohort_md_facts.json`, and the realised family-wise error rates of the seven source methods at the primary setting (MNE, 20 mm; MEG U1 at its final threshold) and four robustness p values are read from `REPORT_SIM_G3.json`; neither file is included (see "Not included"). Design values come from `numbers/local_integrity/config_A.json`.

Values that are not stored as one JSON leaf (sums, counts, ranges, sign flips, percentages) come from four scripts that use arithmetic, counting, sorting, minima and maxima only, with no new statistics. Each writes every value with its operation, its formula and its source files and JSON paths, plus `checks` of the statements that rest on these values:

| Script | Writes |
|---|---|
| `numbers/manuscript/derived/derive_main.py` | `main_derived.json` (main text) |
| `numbers/manuscript/derived/derive_methods.py` | `methods_derived.json` (Methods) |
| `numbers/manuscript/derived/derive_q3.py` | `q3_derived.json` (story-data sections) |
| `numbers/manuscript/supp/derived/derive_supp.py` | `supp_derived.json` (Supplementary figure legends and tables) |

Usage: `python3 derive_<name>.py [--out PATH]`. Supplementary Table 7 is built by `numbers/manuscript/methods/build_table_s1.py [--outdir DIR]`; `supp_table_S1.json` gives every cell with its source file and field. `numbers/local_integrity/code/lint_literals.py <file.py> ... [--out PATH.json]` lists the numeric literals in the figure and number scripts.

`STAGING_MANIFEST.json` gives, for every file in this folder, why it is included: the number in the paper, figure or provenance entry that needs it, or the code folder it belongs to.

## Third-party model checkpoints

The model features in `real/models/d8/` were extracted from public checkpoints, which are not copied here. Each `real/models/d8/*_features.json` lists every checkpoint file with its size and sha256.

| Model | Id and revision | Weights | sha256 |
|---|---|---|---|
| HuBERT-base (features `d8/C_hubert_features.*`) | `facebook/hubert-base-ls960`, revision `dba3bb02fda4248b6e082697eee756de8fe8aa8a` | `pytorch_model.bin`, 377,569,754 bytes (md5 `74df4f01a0f1326e3f6c23819c64868c`) | `062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad` |
| Qwen2.5-14B, base (features `d8/D_q14_features.*`) | Qwen2.5-14B, local copy in folder `Qwen/Qwen2.5-14B`; the revision is fixed by the file checksums | `model-00001-of-00008.safetensors` | `e015e2bc9a26b4e46d77913d8c667608ae7e48aa1eca04af5786c2408f4bc0fa` |
| | | `model-00002-of-00008.safetensors` | `e7efa1adc8257218813dcb494bb2a3d5775fa268735ab39e5b8119e233c21462` |
| | | `model-00003-of-00008.safetensors` | `68127c9bc4fab170f7aaf63d5c7ac9e182afd10b74a1c6bb8025afefc11447cb` |
| | | `model-00004-of-00008.safetensors` | `7250708a789da850ff40a4a5be335971dfa0d2bd7cba2e9905916dab06744d75` |
| | | `model-00005-of-00008.safetensors` | `c2754167c1cbaf94b9af9c7eb646a2286a596f9ded5e2e3c4c5e6a4464352c9e` |
| | | `model-00006-of-00008.safetensors` | `7045cf78c68178b626546982d12b6e9c8e289f1bf1e65c42225ed13e07847180` |
| | | `model-00007-of-00008.safetensors` | `4d870a72c656404ee7524163ba996bf55050fff252dfe639a90715a9e2c47dba` |
| | | `model-00008-of-00008.safetensors` | `9b693615965d8548eab4d1dc6bb578aa063e8656e2b9d25125ad5b8c7f59565f` |
| Gemma-4-12B, text input only (features `d8/D_g12_features.*`) | Gemma-4-12B, local copy in folder `gemma/gemma-4-12B`; the revision is fixed by the file checksum | `model.safetensors`, 23,919,549,408 bytes | `fe054ae05ff7f44318fd8ae90d58992531455c7ed31356704088f0f2d8c8009a` |

The HuBERT `config.json` and `preprocessor_config.json` are included in `real/models/hubert_base_ls960_dba3bb02/`, with `SHA256SUMS.txt` (its entry for `pytorch_model.bin` refers to the weights file, which is not included) and a Git LFS pointer to the weights file. The checkpoints keep their own licences.

## Other inputs

Besides the dataset and the checkpoints, the figure scripts read these display files (md5 as recorded in `figures/out/Fig2.provenance.json`):

| File | md5 |
|---|---|
| fsaverage `surf/lh.inflated` (FreeSurfer) | `95df985980d7eefa009ac104589ee3c5` |
| fsaverage `surf/rh.inflated` | `bb4d58289aefcdf8d017e45e531c4807` |
| fsaverage `surf/lh.sulc` | `d51f208d75e1aba12cea6229f2a65ec0` |
| fsaverage `surf/rh.sulc` | `21663124fe6860dfde882d7cd717bd7b` |
| `fsaverage-ico4-src.fif` (fsaverage ico-4 source space, MNE-Python format) | `888792b7d44a7d48b408b46c25ae90ee` |

## Not included

- `numbers/results_remote/cohort_upstream/cohort_md_facts.json`: E1's EEG background in runs 1 and 2 and the 20-s training-pool minimum, and E5's run-1 source-covariance error-budget ratio and its cap. These are transcribed from text records of the upstream preprocessing, which are not public.
- `real/DEVIATIONS.md`: the deviation register, whose content Supplementary Methods SM17 gives. `derive_methods.py` reads it for one text check and takes no value from it.
- `sim/qc/ssim_g3/REPORT_SIM_G3.json`: the record of a second-pass check of the simulation outputs. The values the paper takes from it are copies of values in `sim/qc/ssim_g3/part_nulls.json` and `part_hq1.json`:
  - `null_fwer_primary/meg` and `null_fwer_primary/eeg`: `part_nulls.json`, `meg_primary_table` and `eeg_primary_table`;
  - `null_fwer_primary/meg_U1_round2`: `part_nulls.json`, `meg_round2_U1`;
  - `hq1_robustness_p_U1_less/exact_wilcox`, `ipsilateral_only_exact`, `sign_test` and `u1_threshold_round1_exact`: `part_hq1.json`, field `p_greater_U1_less` under `a_exact_wilcox_zero_dropped`, `a_ipsilateral_only_exact`, `a_sign_test` and `u1_threshold_sensitivity/round1/exact`.
- `real/code/eeg_iso_diagnostic.py`: a diagnostic script that stage 3 of `run_g2.sh` queues (job `g2_eeg_iso_diag`); no number or figure uses its output.

`derive_main.py` reads `REPORT_SIM_G3.json`, `derive_methods.py` reads `cohort_md_facts.json` and `real/DEVIATIONS.md`, and `build_table_s1.py` reads `cohort_md_facts.json`; these scripts stop when a file they read is missing.

## Compressed files

`sim/results/outcomes_meg.jsonl` and `sim/results/outcomes_eeg.jsonl` are stored as `.gz` files made with `gzip -n -9`. The `-n` option leaves the file name and time out of the header, so the same input always gives the same `.gz`. `gunzip -k sim/results/outcomes_*.jsonl.gz` restores files that are byte-identical to the ones the pipeline wrote and read.

| File | md5 of the `.jsonl` | sha256 of the `.jsonl` | sha256 of the `.jsonl.gz` |
|---|---|---|---|
| `outcomes_meg.jsonl` | `05283ced7e1849b1600002a458519369` | `c259cf0ad00ac4322c8106602caad0832194a2b9cf701ab3ba389797026d9dce` | `4fb00ca5979b453e8e7fa3fb67f81c53bf4daf558bf9afe5b0611edd5b4573dd` |
| `outcomes_eeg.jsonl` | `92863860a76c02c9f451df9759332643` | `a5f3dca8d315579f43ed9281c443a03e1ad06f44d0fdbf799e5dfbbc36da5e4a` | `78ad8d48b3916fc110bfaaa5e8d8582802f3c56b526294dbf025f78c5f0f3107` |

## Provenance

The code in this folder is the latest version of each script. Twelve result files record the md5 of an earlier version of the script that wrote them:

| Result file | Script |
|---|---|
| `real/models/MODELS_FROZEN.json` | `real/code/build_models.py` |
| `real/models/pinned/MODELS_FROZEN_plan_v1.json` | `real/code/build_models.py` |
| `real/models/models_frozen.npz` (block `provenance_json`) | `real/code/build_models.py` |
| `real/models/models_frozen_v2.npz` (block `provenance_json`, carried over from `models_frozen.npz`; its block `provenance_json_v2` matches `real/code/d8_freeze_v2.py`) | `real/code/build_models.py` |
| `real/results/smoke_E9.json` | `real/code/smoke_test.py` |
| `real/results/subjects/E1_commonmetric_grad.json` | `real/code/common_metric.py` |
| `real/results/subjects/E3_commonmetric_grad.json` | `real/code/common_metric.py` |
| `real/results/subjects/E10_commonmetric_grad.json` | `real/code/common_metric.py` |
| `real/results/subjects/E1_commonmetric_grad.npz` | `real/code/common_metric.py` |
| `real/results/subjects/E3_commonmetric_grad.npz` | `real/code/common_metric.py` |
| `real/results/subjects/E10_commonmetric_grad.npz` | `real/code/common_metric.py` |
| `sim/results/pilot_calibration_pass1.json` | `sim/code/pilot_calibrate.py` |

Files written before the main runs also record earlier md5s of the modules they import or of their configuration file:

- `sim/results/`: `B0_inventory.json`, `empirical_cov_build.json`, `pilot_calibration.json`, `pilot_calibration_pass1.json`, `pilot_verification.json`, `snr_levels.json` and `timing_measured.json` (`sim_config.json` in all seven; `simlib/common.py` in all but `timing_measured.json`; `simlib/generator.py` in the four pilot files);
- `real/`: `models/MODELS_FROZEN.json`, `models/pinned/MODELS_FROZEN_plan_v1.json`, `models/models_frozen.npz`, `models/models_frozen_v2.npz`, `results/C0_inventory.json`, `results/C0_D7_IR075.json` and `results/smoke_E9.json` (`config_real.json`, `baselines.py`, `common.py` and `rsa_core.py` in all seven; `smoke_E9.json` also `geometry.py`, `run_source.py`, `run_subject.py` and `stats_real.py`).

`MODELS_FROZEN.json` and `pinned/MODELS_FROZEN_plan_v1.json` also hold a `plan_provenance` block, written by `freeze_plan.py`, that records the md5 of every Python file in `real/code/` and of `config_real.json` at the time the analysis plan was attached; for ten of these files the recorded md5 differs from the file here. Their top-level `code_md5` block repeats the earlier md5s of `build_models.py`, `common.py` and `config_real.json`, and in the pinned file also of `model_layer.py` (`55ac6eb0d0477154d3323dfbe775553e`).

For every other result file that records code md5s, the script, the modules it imports and its configuration file match the files here. `STAGING_MANIFEST.json` (key `recorded_code_md5_differences`) gives the recorded md5 and the md5 of the file here for each difference.

## Checksums

`SHA256SUMS.txt` lists the sha256 of every other file in this folder; check them with `shasum -a 256 -c SHA256SUMS.txt` from this folder. `STAGING_MANIFEST.json` lists, for every file, its source, its md5 at the source and here, and why it is included.

## Licence

The contents of this folder are released under the GNU Lesser General Public License, version 3 only (SPDX identifier `LGPL-3.0-only`), as is the repository, except the HuBERT configuration files in `real/models/hubert_base_ls960_dba3bb02/`, which keep their upstream licence. The recordings belong to the Kymata Soto Language Dataset and are licensed CC BY 4.0 by its authors.
