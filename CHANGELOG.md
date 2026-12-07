# Changelog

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
