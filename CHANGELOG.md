# Changelog

## 0.3.0 — 2026-12-09

### Added
- `rsa_meeg.defaults` (Python) and `rsa_meeg.defaults` (MATLAB): the recommended settings of the accompanying paper as the toolbox defaults. The table of recommended settings (`docs/DEFAULTS.md`, `docs/defaults_table.json`, `rsa_meeg.defaults_table` in MATLAB) is generated from these constants.
  - MEG source-space searchlight: correlation RSA (M1); companion map: neighbourhood ANOVA map (U3).
  - EEG source-space searchlight: crossnobis with diagonal normalisation (M2d), with correlation RSA (M1) available as an explicit `method="M1"` (MATLAB `'Method','M1'`). The default is one constant, `EEG_EXPERIMENT_A_OUTCOME` (MATLAB `d.eeg_experiment_a_outcome`), set to `M2d` from the EEG readout of Experiment A of the paper's benchmark under the rule fixed before that readout (decision files on the analysis machine: `sim/q2mod/results/predictions.json`, key `eeg_default`, md5 `4472132448c1de0f280638a08daf48ff`; `sim/q2mod/results/addendum1_eval.json`, key `m1_eeg_default`, md5 `0b6fe1dc0b05d5cb3540145185b5f2c7`). The constant also accepts `pending`, `undetermined` and `tie`, under which EEG searchlights take an explicit `method` (`M1` or `M2d`).
  - Crossnobis inside source-space searchlights: diagonal normalisation (M2d); crossnobis without normalisation (M2e) is available as an explicit `method="M2e"` (MATLAB `'Method','M2e'`) for MEG and EEG; full normalisation is refused there.
  - Sensor and ROI tests: crossnobis with full normalisation, with the correlation distance reported alongside.
- `python/rsa_meeg/v3core/`: the analysis functions of the paper (`simlib/methods.py`, `simlib/stats.py`, `simlib/geometry.py`, `real/rsa_core.py`, `real/stats_real.py`), byte-identical to the files that were run and to `reproducibility/v3/`, with `MANIFEST_v3core.json` (size, md5, sha256) and `rsa_meeg.integrity.verify_v3core`.
- Python interface over these functions: `rsa_meeg.source` (searchlight RSA, U1, U3), `rsa_meeg.sensor` (sensor and ROI RDMs, model comparison), `rsa_meeg.inference` (sign-flip and cluster-mass tests, max-statistic thresholds, benchmark scoring). The sign-flip tests take `max_exhaustive` (default 16, `inference.SIGNFLIP_MAX_EXHAUSTIVE`), the largest group for which every sign pattern is enumerated, so the paper's exact test with 14 participants is the default; `inference.signflip_cluster_test`, the exhaustive cluster sign-flip test, raises `ValueError` above `max_exhaustive`. MATLAB: `rsa_meeg.signflip_test` (exact test of the mean, `'MaxExhaustive'`, default 16).
- `rsa_meeg.experimental`: MEG+EEG joint readout and distance-sum fusion, flagged experimental (`ExperimentalWarning`; MATLAB warning `rsa_meeg:experimental`).
- MATLAB: `rsa_meeg.version`, `rsa_meeg.defaults`, `rsa_meeg.defaults_table`, `rsa_meeg.source_method`, `rsa_meeg.source_searchlight`, `rsa_meeg.sensor_rdms`, `rsa_meeg.signflip_test`, `rsa_meeg.experimental_distance_sum_fusion`.
- Tests: `python/tests/test_v03.py`, `tests/test_v03_defaults.m`, the cross-language TEST fixture `python/tests/fixtures/v03_cross_language.json` (generator `python/tests/v03_fixture.py`), and `python/tests/fixtures/paper_n14_h1_signflip.json`, a group result of the paper with 14 participants that both languages' exact sign-flip tests reproduce.
- `reproducibility/paper/`: the code behind the paper's numbers, tables and figures (experiment runners, the story analyses with 14 MEG listeners, figure code, number registry), with a map from each figure and table to its script and a manifest of every file.
- Documentation: `docs/DEFAULTS.md` (with the evidence for each default and design guidance on the searchlight radius and the number of repetitions), and new `README.md`, `docs/API.md`, `docs/METHODS.md`, `docs/VALIDATION.md`, `docs/SCIENTIFIC_SCOPE.md`, `docs/REFERENCES.md`.

### Changed
- The 0.2.0-v2 `README.md` and `docs/*.md` moved to `docs/archive_v2/`, and `examples/demo_eeg_meg_spatial_rescue.m` to `examples/archive_v2/`, each marked superseded, and the demo test was removed from `tests/test_v2_new_features.m`. `reproducibility/README.md` (v2 scripts) is marked superseded.
- Version 0.3.0 in `python/pyproject.toml` (now also requiring `scipy`), `rsa_meeg.__version__`, `rsa_meeg.version`, `setup_rsa_meeg`, the MATLAB file headers and `CITATION.cff`.
- `NOTICE` names release 0.3.0; its pointer to the former `provenance/` files is removed.
- Root `SHA256SUMS.txt` regenerated for the files of this release (every tracked file outside `reproducibility/v3/`).
- Tested with Python 3.13.9, numpy 2.3.3, scipy 1.16.2 and MATLAB R2025b.

## reproducibility/v3 — 2026-12-07

### Added
- `reproducibility/v3/`: simulation, story-data, figure and number-derivation code; the frozen models; and the result files behind the numbers and figures of the v3 manuscript. Each code, model and result file is byte-identical to the file that was run or read (the two simulation outcome tables are stored as `.gz`).
- `reproducibility/v3/README.md`, `SHA256SUMS.txt` (sha256 of every other file in the folder) and `STAGING_MANIFEST.json` (source, md5 and reason for inclusion of every file except itself and `SHA256SUMS.txt`).
- `sim/results/outcomes_meg.jsonl` and `outcomes_eeg.jsonl` are stored as deterministic `gzip -n -9` files; the README gives the sha256 of each original and each `.gz`.
- The public third-party checkpoints (HuBERT-base, Qwen2.5-14B, Gemma-4-12B) are listed in the README by id and sha256 (HuBERT-base also by revision) and are not copied.

### Changed
- The descriptions of the three v2 speech models, in the 0.2.0-v2 entry below and in `reproducibility/README.md`, follow the computation in `reproducibility/scripts/v2_04_build_three_tier_speech_model_rdms.py`.
- The root `SHA256SUMS.txt` gives the current sha256 of `README.md`, `CHANGELOG.md` and `reproducibility/README.md`.

## 0.2.0-v2 — 2026-11-10

- **Dual MATLAB (`+rsa_meeg` and `+rsa`) and Python (`python/rsa_meeg`) Toolbox Architecture**:
  - Unified namespace support (`+rsa_meeg` and `+rsa/+sim, +rdm, +mapping, +stats`) in MATLAB alongside a standalone Python package (`python/rsa_meeg`).
- **Biophysical & Multi-Scale Cortical Geodesic Perlin Simulation (`sim.generate_beta_patterns`, `sim.cortical_perlin_noise`)**:
  - Recursive hierarchical condition covariance and multivariate pattern generator supporting the canonical 64-condition (`4 clusters x 16 exemplars`, 2,016 condition pairs) and arbitrary nested cluster trees with exact or Monte Carlo covariance parameterization.
  - 30-scale (`2–60 mm`) cortical geodesic and Euclidean Perlin continuous spatial texture generator with $1/f^\alpha$ spectral weighting and hybrid prestimulus sensor-covariance Cholesky noise synthesis.
- **Analytical Shrinkage Precision & Spatiotemporal Searchlight Fusion (`rdm.shrinkage_precision`, `rdm.searchlight`)**:
  - Analytical Ledoit-Wolf, Oracle Approximating Shrinkage (OAS), fixed-$\lambda$, and diagonal noise precision matrix estimation ($\mathbf{P} = \hat{\boldsymbol{\Sigma}}^{-1}$) across spatial, temporal, and spatiotemporal searchlights to project out zero-lag volume-conducted crosstalk and rescue scalp EEG cortical localization.
- **Three-Tier Zero-Tie Continuous Speech RDM Parameterization & Partial Rank Regression (`mapping.partial_compare`)**:
  - Speech model RDMs built by `reproducibility/scripts/v2_04_build_three_tier_speech_model_rdms.py`. Model 1, loudness: a band-power loudness proxy (32 ERB-spaced bands from 80 to 8,000 Hz, band power compressed by the exponent 0.23), as its mean log value over the first 100 ms after word onset and the change from the 50 ms before onset. Model 2, the word-initial spectral centroid on the ERB scale and the periodicity-weighted, mean-centered log fundamental frequency over the first 100 ms, residualized against Model 1 (and the fundamental frequency also against the centroid). Model 3, manner prototypes (fixed coordinates of 4 manner families on burst, voicing-to-frication and F1/F2 axes) plus 0.22 times the z-scored acoustic residuals on the same axes (the acoustic measures after removing Models 1 and 2), residualized against Model 1. Euclidean RDMs of the z-scored features over the 64 words, with all 2,016 word-pair distances distinct (`0.00%` tie fraction).
  - Analytical QR rank-residualized partial Spearman and partial Pearson RDM regression controlling for nested acoustic/phonological or lexical covariates.
- **Complete V2 Manuscript Reproducibility Suite (`reproducibility/`)**:
  - Added full Stage 1–3 experiment scripts (`v2_01`–`v2_10`, `v2_12`) and numerical figure sources reproducing Main Figures 1–8, Supplementary Figures S1–S10, Table 1, and Supplementary Tables S1–S6.
  - Removed obsolete pre-V2 `0.1.0-dev` legacy migration tables, 23-epoch toy MNE sample exporters, and deprecated benchmark scripts.
