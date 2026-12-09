# Code behind the paper

This folder holds the code that produced the numbers, tables and figures of the accompanying paper, *Representational similarity analysis for MEG and EEG: a calibrated benchmark, a spoken-story demonstration and recommended settings, implemented as toolbox defaults*: the runners of Exps A–C, of the Q1 re-analysis and of the whole-cortex searchlight with each distance, the wrapper that runs the story analyses with 14 MEG listeners, the figure code, the independent checks whose values the paper reports, and the number registry with the code that builds it. Data and result files are not included; the story data are the Kymata Soto Language Dataset (https://doi.org/10.17605/OSF.IO/QDZGH).

Every file is the file as run, with local absolute paths replaced by environment variables (see [Paths](#paths)). [MANIFEST.json](MANIFEST.json) lists each file with its original path, the md5 of the file as run, its md5 here and the number of paths replaced; the root `SHA256SUMS.txt` covers every file of this folder.

## Layout

| Folder | Content |
|---|---|
| `experiments/exp_A_B/` | Exp A (MEG, EEG and the joint readout: null calibration, grid of virtual-group realisations, evaluation of P1–P5 and the EEG default; `launch_q2.sh`, `run_q2.py`, `evaluate_q2.py`) and Exp B (forward physics of the shared heads; `expB.py`) |
| `experiments/exp_A_addendum/` | evaluation of the Exp A addendum (`q2_addendum1_eval.py`), run after the Exp A evaluation |
| `experiments/q1_reanalysis/` | Q1 re-analysis of the stored simulation outputs: criteria, tests, tiers, null blocks and the settings sweep (`run_D.sh`, `q1_reanalysis.py`) |
| `experiments/exp_C_whole_cortex/` | Exp C, gradiometer and EEG fusion (`run_c16.sh`, `c16_subject.py`, `c16_group.py`, `fusion_core.py`), and the whole-cortex searchlight with each distance (`run_e17.sh`, `e17_subject.py`, `e17_group.py`) |
| `experiments/story_n14/` | story analyses with 14 MEG listeners: `make_tree.py` writes the analysis tree and its configuration `config_real_meg14.json` (the frozen configuration with the two added listeners and every sign pattern enumerated for 14 listeners); `run_meg14.sh` runs the frozen story scripts and Exp C through `meg14_run.py`; `qc_meg14.py` and `meg14_facts.py` check and summarise the run |
| `figures/python/` | figure scripts and their library; the scripts of Figs 2, S2, S4 and S7–S9 draw the paper's figures, and `tableS13_values.py` writes the values of Table S13 |
| `figures/python_n14/` | figure scripts with 14 MEG listeners (Figs 1, 3–6, S1, S10–S12), the driver `run_m14_chain.sh` and `COPIES.json`, which lists every change from the scripts they copy |
| `figures/base/` | base figure library and the scripts of Figs S3 and S6 |
| `figures/matlab/`, `figures/matlab_n14/` | MATLAB/FieldTrip scripts of the brain and sensor maps (Figs 1d, 2e, 3a, 4c, S2, S7–S9); `matlab_n14/` draws Figs 1d and 4c with 14 MEG listeners |
| `figures/maps/` | composition of the map panels into the figures, with its tests |
| `figures/final_figures_manifest.json` | md5 of every final figure file, with the md5 of the registry the figures were drawn with |
| `figures/checks/`, `figures/checks_n14/` | independent checks of the figure values (head positions, topographies, cortex maps, cluster sites) |
| `checks/simulation/` | independent recomputation of the Exp A and B results |
| `numbers/` | the number registry (`registry.json.gz`), the index of the earlier section registries it builds on (`base_index.json.gz`), the map from earlier keys to the keys with 14 MEG listeners (`key_map.json`), the registry pin record (`registry_pin.json`) and the code that builds the registry (`code/`) |
| `tables/` | Supplementary Table S1: `build_table_s1_m14.py` runs the base builder `build_table_s1.py` on the group file with 14 MEG listeners; `apply_table_s1_m14.py` places the table |

The runners import the frozen simulation and story pipelines and the base figure library from the analysis folder. The same files, byte for byte, are in the frozen pipeline tree of this repository, listed in [../README.md](../README.md).

## Figures

| Figure | Script |
|---|---|
| Fig 1 | `figures/python_n14/prep_fig1_m14.py`, then `fig1_m14.py`; panel d from `figures/matlab_n14/` |
| Fig 2 | `figures/python/fig2.py`; panel e from `figures/matlab/` |
| Fig 3 | `figures/python_n14/fig3_m14.py`; panel a from `figures/matlab/` |
| Fig 4 | `figures/python_n14/fig4_m14.py`; panel c from `figures/matlab_n14/` |
| Fig 5 | `figures/python_n14/fig5_m14.py` |
| Fig 6 | `figures/python_n14/fig6_m14.py` |
| Fig S1 | `figures/python_n14/figS1_m14.py` |
| Figs S2, S7, S8, S9 | `figures/python/figA_supp.py`; maps from `figures/matlab/` |
| Fig S3 | `figures/base/figS3.py` |
| Fig S4 | `figures/python/figS4.py` |
| Fig S6 | `figures/base/figS6.py`, run on the results with 14 MEG listeners by `figures/python_n14/run_m14.py` |
| Fig S10 | `figures/python_n14/figS10_m14.py` |
| Fig S11 | `figures/python_n14/figS11_m14.py` |
| Fig S12 | `figures/python_n14/figS12_m14.py` |

## Tables

Every number in the text, the tables and the figure legends is a registry key (`numbers/registry.json.gz`). Each entry holds its value, its source file with md5 and JSON path (or the computation from such files) and how it was verified; the scripts below write the source files.

| Table | Source |
|---|---|
| Table 1 | `experiments/exp_A_B/evaluate_q2.py`, `experiments/q1_reanalysis/q1_reanalysis.py` and the story analyses (`experiments/story_n14/`) |
| Table 2 | `experiments/q1_reanalysis/q1_reanalysis.py`, `experiments/exp_A_B/evaluate_q2.py` |
| Table S1 | `tables/build_table_s1_m14.py`, then `tables/apply_table_s1_m14.py` |
| Table S2 | labels and freeze times, recorded in the registry |
| Table S3 | `experiments/exp_C_whole_cortex/` (whole-cortex searchlight with each distance) |
| Table S4 | `experiments/exp_A_B/evaluate_q2.py` and `expB.py`; recomputed values from `checks/simulation/` |
| Table S5 | `experiments/exp_A_B/evaluate_q2.py`, `experiments/exp_A_addendum/q2_addendum1_eval.py` |
| Table S6 | `experiments/exp_C_whole_cortex/` (Exp C) |
| Tables S7–S11 | `experiments/q1_reanalysis/q1_reanalysis.py` |
| Table S12 | `experiments/exp_A_B/evaluate_q2.py` |
| Table S13 | `figures/python/tableS13_values.py` and `experiments/q1_reanalysis/q1_reanalysis.py` |
| Table S14 | `experiments/exp_A_B/evaluate_q2.py` |

## Paths

| Variable | Meaning |
|---|---|
| `RSA_MEEG_ROOT` | the analysis folder: it holds the analysis tree (folder name in `MANIFEST.json`, `analysis_tree`) and the Python environment `venv/` |
| `RSA_MEEG_NUMBERS_ROOT` | the folder holding the two result trees that the registry paths name |
| `RSA_MEEG_CHECK_DIR` | the work folder of the simulation checks |
| `RSA_MEEG_HOST` | the ssh login of the analysis machine (two derive scripts in `numbers/code/` read values there) |
| `MATLAB` | the MATLAB binary (default `matlab`) |

Python files read the folders with `os.environ`, shell scripts with `${VARIABLE:?}`, MATLAB files with `getenv`; records (JSON, comments) show `$VARIABLE`. The software versions are those given in the paper's Methods.

## Running

The scripts sit in the analysis tree under the folders given in `MANIFEST.json` (`source`). The drivers of the experiments check their scripts and inputs against the frozen specification before they run; `source_md5` in `MANIFEST.json` is the md5 of each script as run.

1. **Story analyses with 14 MEG listeners.** `make_tree.py`, then `run_meg14.sh 1`, `run_meg14.sh 2` and `run_meg14.sh 3` (re-extraction of the two added listeners, per-listener jobs, group analyses), then `qc_meg14.py` and `meg14_facts.py`.
2. **Exps A and B.** `launch_q2.sh` (null calibration, thresholds, grid, evaluation); `expB.py heads`, then `expB.py group`; after the evaluation, `q2_addendum1_eval.py`.
3. **Q1 re-analysis.** `run_D.sh`.
4. **Exp C and the whole-cortex searchlight.** `run_c16.sh` and `run_e17.sh`, each job through `launch_job.sh`.
5. **Figures.** The MATLAB map scripts in `figures/matlab/` through its chain script; `figures/python/run.sh <script>` for each script of `figures/python/`; for the figures with 14 MEG listeners, `figures/python_n14/setup_m14.sh` once, then `run_m14_chain.sh` with `STAGE=pre` and then `STAGE=figs`.
6. **Registry.** The derive scripts in the subfolders of `numbers/code/` write the derived values; the builder in `numbers/code/` (commands `build`, `verify`, `pin`) reads the result trees and writes the registry. The builder runs from `local_integrity/code/` of the result tree that holds the registry (its `--root`); `MANIFEST.json` gives each file's place there.
