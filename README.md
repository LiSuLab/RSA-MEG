# RSA-MEEG toolbox for MATLAB and Python (0.3.0)

RSA-MEEG computes representational similarity analysis (RSA) of MEG and EEG data in source space and at the sensors, with the recommended settings of the accompanying paper as its defaults:

> **Representational similarity analysis for MEG and EEG: a calibrated benchmark, a spoken-story demonstration and recommended settings, implemented as toolbox defaults**
> Jingmin An, Cai Wingfield, Chengxuan Li, Andrew Thwaites, and Li Su (2026).
> Repository: [https://github.com/LiSuLab/RSA-MEG/tree/rsa-meeg](https://github.com/LiSuLab/RSA-MEG/tree/rsa-meeg)

Version 0.3.0 adds three things to the 0.2 toolbox:

- **The analysis functions of the paper**, included byte for byte in `python/rsa_meeg/v3core/` with an md5 and sha256 manifest, under a thin documented interface (`rsa_meeg.source`, `rsa_meeg.sensor`, `rsa_meeg.inference`).
- **The recommended settings as defaults**, held as constants in `rsa_meeg.defaults` (Python) and `rsa_meeg.defaults` (MATLAB). The table of recommended settings, [docs/DEFAULTS.md](docs/DEFAULTS.md), is generated from these constants.
- **MATLAB counterparts** of the default analyses (`rsa_meeg.source_searchlight`, `rsa_meeg.sensor_rdms`), tested against the Python output.

## Recommended settings

| Analysis | Default |
|---|---|
| Source-space searchlight, MEG | correlation RSA (M1), with the neighbourhood ANOVA map (U3) as a model-free companion map |
| Source-space searchlight, EEG | crossnobis with diagonal normalisation (M2d), with the neighbourhood ANOVA map (U3) as a model-free companion map; correlation RSA (M1) with `method="M1"`; see [docs/DEFAULTS.md](docs/DEFAULTS.md) |
| Crossnobis inside source-space searchlights | diagonal normalisation (M2d) |
| Sensor and ROI tests | crossnobis with full normalisation, with the correlation distance reported alongside |
| MEG+EEG joint readout and fusion | experimental helpers (`rsa_meeg.experimental`) |

The full table, with the Python and MATLAB parameter of each setting and the evidence for each default, is [docs/DEFAULTS.md](docs/DEFAULTS.md). Print it from the code with `python -m rsa_meeg.defaults` (or `--json`), or in MATLAB with `struct2table(rsa_meeg.defaults_table)`.

## Design guidance

- **Searchlight radius.** The radius is set by the user (`radius_mm` in Python; the neighbourhoods in MATLAB). Match it to the point spread of the inverse operator that produced the source estimates. The benchmark value used in the paper is 20 mm (the paper, Fig 6).
- **Repetitions.** More repetitions per condition is the first design lever (the paper, Fig 6).

## Quick start: Python

The package needs `numpy` and `scipy`. From the repository root:

```bash
pip install -e ./python                                  # or: export PYTHONPATH=$PWD/python
python -m unittest discover -s python/tests -t python/tests -v
```

Source-space searchlight RSA of one participant (single-trial source estimates `Y`, shape sources x repetitions x conditions):

```python
import rsa_meeg
from rsa_meeg import source

sl = source.make_searchlight(geodesic_distances_mm, radius_mm=20)   # 20 mm: the benchmark value of the paper
out = source.searchlight_rsa(Y, sl, model_rdm, modality="meg")      # correlation RSA (M1)
rho_map, u3_map = out["map"], out["companion"]                      # M1 map and neighbourhood ANOVA map (U3)

out_eeg = source.searchlight_rsa(Y_eeg, sl_eeg, model_rdm, modality="eeg", method="M2d")
```

Sensor or ROI RDMs over time windows (epochs `X`, shape 64 conditions x repetitions x channels x samples; the Python `sensor_rdms` takes 64 conditions only, and the MATLAB `rsa_meeg.sensor_rdms` takes 3 or more):

```python
from rsa_meeg import sensor, inference

wins = sensor.make_windows(n_samples=X.shape[3], width=10, step=5)
rdms = sensor.sensor_rdms(X, mask, wins)            # crossnobis (full normalisation) and correlation distance
rho = sensor.compare_models(rdms["crossnobis"], {"model": model_rdm}, covariates=[cov_rdm])
group = inference.signflip_test(per_participant_values)
```

## Quick start: MATLAB

```matlab
setup_rsa_meeg
d = rsa_meeg.defaults;                         % recommended settings
struct2table(rsa_meeg.defaults_table)          % the table of recommended settings
out = rsa_meeg.source_searchlight(Y, neighbourhoods, model_rdm, 'Modality', 'meg');
rd = rsa_meeg.sensor_rdms(X, mask, [1 10; 6 15]);
results = run_tests;                           % full MATLAB test suite
demo = demo_synthetic('eeg', false);           % 0.2 synthetic example (also 'mag', 'grad', 'source')
```

## What is in the repository

| Path | Content |
|---|---|
| `python/rsa_meeg/defaults.py` | recommended settings as constants; `as_table()`, `as_markdown()`, `as_json()` |
| `python/rsa_meeg/source.py` | source-space searchlight RSA (M1, M2d), cross-validated ANOVA map (U1), neighbourhood ANOVA map (U3) |
| `python/rsa_meeg/sensor.py` | sensor and ROI RDMs (crossnobis with full normalisation, correlation distance), model comparison |
| `python/rsa_meeg/inference.py` | sign-flip tests, cluster-mass tests, max-statistic thresholds, benchmark scoring |
| `python/rsa_meeg/experimental.py` | MEG+EEG joint readout and distance-sum fusion (experimental) |
| `python/rsa_meeg/integrity.py` | md5/sha256 check of the byte-identical analysis modules |
| `python/rsa_meeg/v3core/` | the analysis functions of the paper, byte-identical, with `MANIFEST_v3core.json` |
| `python/rsa_meeg/{sim,rdm,mapping,stats}.py` | 0.2 Python modules |
| `+rsa_meeg/` | MATLAB package: 0.3 defaults and analyses (`defaults`, `defaults_table`, `source_method`, `source_searchlight`, `sensor_rdms`, `signflip_test`, `experimental_distance_sum_fusion`, `version`) and the 0.2 data contract, searchlights, mapping and inference |
| `+rsa/` | 0.2 MATLAB forwarding aliases |
| `docs/` | [DEFAULTS](docs/DEFAULTS.md), [API](docs/API.md), [METHODS](docs/METHODS.md), [VALIDATION](docs/VALIDATION.md), [SCIENTIFIC_SCOPE](docs/SCIENTIFIC_SCOPE.md), [REFERENCES](docs/REFERENCES.md) |
| `docs/archive_v2/`, `examples/archive_v2/` | 0.2.0-v2 documentation and demo, marked superseded |
| `reproducibility/paper/` | code behind the paper's numbers, tables and figures: the experiment runners, the story analyses with 14 MEG listeners, the figure code and the number registry, with `MANIFEST.json` |
| `reproducibility/v3/` | frozen simulation and story pipelines, frozen models and the result files they wrote, on which the paper's code builds (own `SHA256SUMS.txt` and `STAGING_MANIFEST.json`) |
| `reproducibility/` (other files) | v2 manuscript scripts and result files, marked superseded |

[`reproducibility/paper/`](reproducibility/paper/README.md) maps each figure and table of the paper to its script and gives the run order; [`reproducibility/v3/`](reproducibility/v3/README.md) gives the environment, the data source (Kymata Soto Language Dataset, https://doi.org/10.17605/OSF.IO/QDZGH) and how to re-run the frozen pipelines. The root `SHA256SUMS.txt` covers every tracked file outside `reproducibility/v3/`.

## Licence and citation

Released under **LGPL-3.0-only**; see [COPYING.LESSER](COPYING.LESSER), [COPYING](COPYING), [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff). Cite the accompanying paper, this release (tag `rsa-meeg-0.3.0` of the repository) and the methods listed in [docs/REFERENCES.md](docs/REFERENCES.md).
