# Recommended settings (toolbox defaults), RSA-MEEG 0.3

The recommended settings of the accompanying paper are the defaults of this toolbox. They are constants in `python/rsa_meeg/defaults.py` and `+rsa_meeg/defaults.m`; the analysis functions read them. The table below is generated from the Python constants (`python -m rsa_meeg.defaults`), and `docs/defaults_table.json` holds the same rows as JSON. `python/tests/test_v03.py` checks that both files equal the current output of the code, and `tests/test_v03_defaults.m` checks that `rsa_meeg.defaults_table` in MATLAB gives the same rows.

<!-- BEGIN GENERATED TABLE: python -m rsa_meeg.defaults -->
| Setting | MEG | EEG | Python | MATLAB |
|---|---|---|---|---|
| Source-space searchlight RSA | correlation RSA (M1) | crossnobis with diagonal normalisation (M2d) | rsa_meeg.source.searchlight_rsa(Y, sl, model_rdm, modality=..., method=None) | rsa_meeg.source_searchlight(Y, neighbourhoods, model_rdm, 'Modality', ...) |
| Model-free companion map | neighbourhood ANOVA map (U3) | neighbourhood ANOVA map (U3) | returned by searchlight_rsa() as 'companion' (companion=True) | returned by rsa_meeg.source_searchlight as out.companion |
| Crossnobis normalisation in source-space searchlights | diagonal (M2d) | diagonal (M2d) | method='M2d'; method='M2e' gives crossnobis without normalisation; method='M2' raises ValueError | 'Method','M2d'; 'Method','M2e' gives crossnobis without normalisation; 'Method','M2' raises rsa_meeg:defaults:FullNormalisationInSource |
| Sensor and ROI tests | crossnobis with full normalisation; correlation distance reported alongside | crossnobis with full normalisation; correlation distance reported alongside | rsa_meeg.sensor.sensor_rdms(X, mask, windows) returns both RDM sets | rsa_meeg.sensor_rdms(X, mask, windows) returns both RDM sets |
| MEG+EEG joint readout and fusion | experimental | experimental | rsa_meeg.experimental (ExperimentalWarning) | rsa_meeg.experimental_distance_sum_fusion (warning rsa_meeg:experimental) |
<!-- END GENERATED TABLE -->

## Evidence for the defaults

- **MEG source-space searchlight, correlation RSA (M1):** the paper's Q1 benchmark (Fig 2; pooled clean and true counts).
- **EEG source-space searchlight, crossnobis with diagonal normalisation (M2d):** Experiment A of the paper, under the rule fixed before its readout; decision files under the analysis root: `sim/q2mod/results/predictions.json` (key `eeg_default`, md5 `4472132448c1de0f280638a08daf48ff`) and `sim/q2mod/results/addendum1_eval.json` (key `m1_eeg_default`, md5 `0b6fe1dc0b05d5cb3540145185b5f2c7`).
- **Neighbourhood ANOVA map (U3) as companion map, MEG and EEG:** the paper's Q1 benchmark (pooled clean true counts).
- **Diagonal normalisation of crossnobis in source-space searchlights:** the paper, Fig 6.
- **Sensor and ROI tests, crossnobis with full normalisation and the correlation distance:** the paper, Discussion.

## Method names

The same names are used in the code, the documentation and the paper.

| Code | Name | Definition (details in [METHODS.md](METHODS.md)) |
|---|---|---|
| U1 | cross-validated ANOVA map | per source, the cross-validated between-condition variance divided by the within-condition variance |
| U3 | neighbourhood ANOVA map | U1 averaged over each searchlight neighbourhood |
| U2 | encoding model | per source, the cross-validated correlation between predicted and held-out condition means |
| M1 | correlation RSA | searchlight RDM of correlation distances between condition-mean patterns, compared with the model RDM by Spearman correlation |
| M2d | crossnobis with diagonal normalisation | searchlight crossnobis RDM with each source scaled by its residual variance, compared with the model RDM by Spearman correlation |
| M2 | crossnobis with full normalisation | crossnobis on data whitened by the Ledoit-Wolf shrunk residual covariance; the sensor and ROI setting |

## Source-space searchlights

Every source-space searchlight returns its RSA map together with the neighbourhood ANOVA map (U3), the model-free companion map, and the cross-validated ANOVA map (U1) it is built from.

- **MEG.** `method=None` gives correlation RSA (M1). Crossnobis with diagonal normalisation is available as `method="M2d"`.
- **EEG.** `method=None` gives crossnobis with diagonal normalisation (M2d). Correlation RSA is available as `method="M1"`. The EEG default is set by one constant, `EEG_EXPERIMENT_A_OUTCOME` in Python and `d.eeg_experiment_a_outcome` in MATLAB, whose value `"M2d"` comes from the EEG readout of Experiment A of the benchmark in the accompanying paper, under a rule fixed before that readout. The constant accepts these values:

| Value | EEG source-space searchlight with `method=None` |
|---|---|
| `"M1"` | correlation RSA (M1) |
| `"M2d"` | crossnobis with diagonal normalisation (M2d) |
| `"pending"`, `"undetermined"`, `"tie"` | raises `EEGMethodRequired` (Python) or `rsa_meeg:defaults:EEGMethodRequired` (MATLAB); the call names `method="M1"` or `method="M2d"` |

An explicit `method="M1"`, `method="M2d"` or `method="M2e"` (crossnobis without normalisation) is accepted for both modalities under every value.

- **Crossnobis normalisation.** Crossnobis inside source-space searchlights uses diagonal normalisation (M2d); crossnobis without normalisation is available as `method="M2e"` (MATLAB `'Method','M2e'`). Full normalisation (`method="M2"`) is the sensor and ROI setting, and source-space calls with it raise `ValueError` (Python) or `rsa_meeg:defaults:FullNormalisationInSource` (MATLAB).

### Setting the EEG default

The EEG default is one line in each language:

```text
python/rsa_meeg/defaults.py:   EEG_EXPERIMENT_A_OUTCOME = "M2d"
+rsa_meeg/defaults.m:          d.eeg_experiment_a_outcome = 'M2d';
```

After changing both lines to the same value, regenerate the generated files and run both test suites:

```bash
PYTHONPATH=python python -m rsa_meeg.defaults --write-docs docs    # docs/defaults_table.json and the table above
python -m unittest discover -s python/tests -t python/tests
matlab -batch "results = run_tests;"
```

## Design guidance

- **Searchlight radius.** The radius is set by the user: `radius_mm` of `rsa_meeg.source.make_searchlight` in Python, the neighbourhoods passed to `rsa_meeg.source_searchlight` in MATLAB. Match it to the point spread of the inverse operator that produced the source estimates. The benchmark value used in the paper is 20 mm (the paper, Fig 6).
- **Repetitions.** More repetitions per condition is the first design lever (the paper, Fig 6).

## Sensor and ROI tests

`rsa_meeg.sensor.sensor_rdms` (Python) and `rsa_meeg.sensor_rdms` (MATLAB) return, for each time window, the crossnobis RDM with full normalisation and the correlation-distance RDM of the condition-mean patterns. Report both; the crossnobis RDM is the primary distance.

## Experimental helpers

The MEG+EEG joint readout and fusion helpers are experimental in 0.3: their interface can change in a later release.

- Python: `rsa_meeg.experimental.joint_whitened_data`, `distance_sum_fusion` and `fusion_rdms` emit `rsa_meeg.experimental.ExperimentalWarning` on every call.
- MATLAB: `rsa_meeg.experimental_distance_sum_fusion` issues the warning `rsa_meeg:experimental` on every call.
