# API reference, RSA-MEEG 0.3

Every function has a docstring (Python) or help text (MATLAB) with the full argument list. This page gives the data conventions and the functions of the 0.3 interface. Recommended settings and method names: [DEFAULTS.md](DEFAULTS.md). Definitions: [METHODS.md](METHODS.md).

## Data conventions

| Object | Python | MATLAB |
|---|---|---|
| Source single trials `Y` | array (sources, repetitions, conditions); one trial per condition and repetition; at least 2 repetitions and 3 conditions | same layout, `double` |
| Sensor or ROI epochs `X` | array (64 conditions, repetitions, channels, samples) with a boolean `mask` (64, repetitions), true for a retained epoch | (conditions, repetitions, channels, samples) and a logical `mask` |
| RDM vector | condition pairs in `scipy.spatial.distance.pdist` order: upper triangle, row-major (`numpy.triu_indices(C, 1)`) | same order |
| Time windows | list of dicts with sample indices `i0` (inclusive) and `i1` (exclusive), e.g. from `sensor.make_windows` | n x 2 matrix `[first last]`, 1-based, inclusive |
| Searchlight | `source.make_searchlight(D, radius_mm)` from a sparse source x source distance matrix in mm (self distance stored as a small positive number, e.g. 1e-6) | cell array, one vector of source indices per centre (including the centre) |

The sensor and ROI functions of the Python interface take 64 conditions, the design of the story data they were written for; the MATLAB `rsa_meeg.sensor_rdms` takes any number of conditions from 3.

## Python

### `rsa_meeg.defaults`

| Name | Content |
|---|---|
| `VERSION` | `"0.3.0"` |
| `EEG_EXPERIMENT_A_OUTCOME` | the EEG source-space default, `"M2d"`; accepted values `"M1"`, `"M2d"`, `"pending"`, `"undetermined"`, `"tie"` |
| `MEG_SOURCE_SEARCHLIGHT_METHOD`, `SOURCE_SEARCHLIGHT_METHODS`, `SOURCE_COMPANION_MAP`, `SOURCE_CROSSNOBIS_NORMALISATION`, `SENSOR_ROI_DISTANCE`, `SENSOR_ROI_NORMALISATION`, `SENSOR_ROI_ALSO_REPORT`, `EXPERIMENTAL_HELPERS`, `METHOD_NAMES` | the recommended settings |
| `resolve_source_method(modality, method=None, outcome=None)` | the method a source-space searchlight uses (explicit `M1`, `M2d` or `M2e`); raises `EEGMethodRequired` or `ValueError` |
| `eeg_source_default(outcome=None)`, `source_default(modality, outcome=None)` | the default method, or `None` for EEG under `"pending"`, `"undetermined"`, `"tie"` |
| `as_table(outcome=None)`, `as_markdown()`, `as_json()` | the table of recommended settings |
| `write_docs(docs_dir)` | regenerate `docs/defaults_table.json` and the table block of `docs/DEFAULTS.md` |
| `EEGMethodRequired` | subclass of `ValueError` |

Command line: `python -m rsa_meeg.defaults [--json | --write-docs DOCS_DIR]`.

### `rsa_meeg.source`

| Function | Returns |
|---|---|
| `make_searchlight(distances, radius_mm)` | searchlight object (attributes `A`, `A_mean`, `sizes`, `V`, `blocks`) |
| `searchlight_rsa(Y, sl, model_rdm, *, modality, method=None, companion=True, rdm_centres=())` | dict: `map` (Spearman rho per source), `method`, `method_name`, `U1`, `companion` (U3), `companion_name`, `rdms` (searchlight RDMs at `rdm_centres`), `modality` |
| `anova_maps(Y)` | dict: `U1` and the classic one-way `F` per source |
| `neighbourhood_anova_map(U1, sl)` | U3 |
| `residual_variance(Y)` | per-source residual variance (the M2d normalisation) |
| `model_rank_vector(model_rdm)` | centred unit-norm average ranks of a model RDM |

### `rsa_meeg.sensor`

| Function | Returns |
|---|---|
| `make_windows(n_samples, width, step, start=0)` | list of windows |
| `sensor_rdms(X, mask, windows, *, normalisation="full", also_correlation=True)` | dict: `crossnobis` (windows x pairs), `correlation` (windows x pairs), `lw_shrinkage`, `crossnobis_min_fold_pairs`, `normalisation`. Takes 64 conditions only (`X` of shape (64, repetitions, channels, samples)); for other numbers of conditions use the MATLAB `rsa_meeg.sensor_rdms`, which takes 3 or more |
| `whiten(X, mask)` | (whitened `X`, whitening matrix, Ledoit-Wolf shrinkage) |
| `compare_models(rdms, models, covariates=(), rank=True)` | dict model name -> partial Spearman correlation per window (`rank=False`: partial Pearson) |
| `sensor_crossnobis_rho(z, model_rdm)` | dict: `rho`, `lw_shrinkage`; whole-array crossnobis RSA on whitened data (channels, repetitions, conditions), any number of conditions |

### `rsa_meeg.inference`

| Function | Test |
|---|---|
| `signflip_test(x, max_exhaustive=16)` | one-sided sign-flip test of the group mean (every sign pattern up to `max_exhaustive` participants, random sign patterns above) |
| `cluster_test_windows(X, p_thresh=0.05, max_exhaustive=16)` | two-sided sign-flip cluster-mass test over time windows, X (participants, windows) |
| `cluster_test_graph(X, adjacency, p_thresh=0.05, max_exhaustive=16)` | two-sided sign-flip cluster-mass test on a graph or on graph x windows |
| `signflip_cluster_test(X, adjacency, alpha=0.05, max_exhaustive=16)` | one-sided exhaustive sign-flip cluster-mass test on a mesh; up to `max_exhaustive` participants, `ValueError` above |
| `estimation(x, alpha=0.05)` | mean with t-based confidence interval, d_z with noncentral-t interval |
| `maxstat_threshold(null_maxima, quantile=0.95)` | max-statistic threshold from the group-map maxima of null groups |

`max_exhaustive` (default `inference.SIGNFLIP_MAX_EXHAUSTIVE` = 16) is the largest group for which the sign-flip tests enumerate every sign pattern, so groups of up to 16 participants get the exact test; the paper's sensor analyses with 14 participants are exact tests. Time, and for the cluster tests memory, grows with the number of sign patterns.
| `score_clusters(group_map, significant, adjacency, truth_mask)` | `(outcome, n_true, n_false)`, outcome in `none`, `only_true`, `true_plus_false`, `only_false` |
| `peak_error(group_map, dist_geo, dist_eu, patch_vertices)` | peak localisation error (geodesic mm, Euclidean mm, peak index) |

### `rsa_meeg.experimental` (experimental)

`joint_whitened_data(*arrays, axis=0)`, `distance_sum_fusion(raw_rdms, n_features)`, `fusion_rdms(Xw_list, mask, windows)`. Every call emits `ExperimentalWarning`.

### `rsa_meeg.integrity`

`verify_v3core(repo_root=None, original_roots=(), package_dir=None)` checks the md5 and sha256 of every module in `rsa_meeg/v3core/` against `MANIFEST_v3core.json`; with `repo_root`, also against the copies in `<repo_root>/reproducibility/v3/`; with `original_roots`, also against the files that were run (folders holding `sim/code/` and `real/code/`). Returns `{"all_identical", "n_files", "files"}`.

### Modules carried over from 0.2

`rsa_meeg.sim` (`generate_beta_patterns`, `cortical_perlin_noise`), `rsa_meeg.rdm` (`shrinkage_precision`, `compute_rdm`, `build_three_tier_speech_rdms`), `rsa_meeg.mapping` (`compare_rdm`, `partial_compare_rdm`) and `rsa_meeg.stats` (`group_permutation_test`, `bh_fdr`) are unchanged.

## MATLAB

### 0.3 functions (`+rsa_meeg`)

| Function | Content |
|---|---|
| `rsa_meeg.version` | `'0.3.0'` |
| `rsa_meeg.defaults` | struct of recommended settings; `d.eeg_experiment_a_outcome` holds the EEG value |
| `rsa_meeg.defaults_table(outcome)` | struct array with fields `setting`, `MEG`, `EEG`, `python`, `matlab`; equal to the Python `as_table()` |
| `rsa_meeg.source_method(modality, method, outcome)` | method of a source-space searchlight; error identifiers `rsa_meeg:defaults:EEGMethodRequired`, `FullNormalisationInSource`, `Method`, `Modality`, `Outcome` |
| `rsa_meeg.source_searchlight(Y, neighbourhoods, model_rdm, 'Modality', m, 'Method', [], 'Companion', true)` | `out.map`, `out.U1`, `out.companion` (U3), `out.method`, `out.method_name`, `out.companion_name`, `out.modality` |
| `rsa_meeg.sensor_rdms(X, mask, windows)` | `out.crossnobis`, `out.correlation`, `out.lw_shrinkage`, `out.crossnobis_min_fold_pairs`, `out.normalisation` |
| `rsa_meeg.signflip_test(x, 'MaxExhaustive', 16)` | exact one-sided sign-flip test of the group mean (every sign pattern; same statistic and rule as the Python `signflip_test`); `out.mean`, `out.p_one_sided`, `out.n_signs`; error `rsa_meeg:inference:TooManyParticipants` above `MaxExhaustive` |
| `rsa_meeg.experimental_distance_sum_fusion(raw_rdms, n_features)` | experimental; warning `rsa_meeg:experimental` |

### Functions carried over from 0.2

The 0.2 MATLAB functions keep their names and behaviour; `help <function>` gives their options.

| Area | Functions |
|---|---|
| Data contract | `rsa_meeg.dataset`, `rsa_meeg.validate_dataset` |
| Input | `rsa_meeg.io.from_eeglab`, `from_fieldtrip`, `from_stc`, `read_stc`, `write_stc`, `read_surface`, `read_label` |
| Geometry | `rsa_meeg.geometry.neighborhoods`, `mesh_adjacency`, `spacetime_adjacency` |
| RDMs | `rsa_meeg.rdm.searchlight`, `shrinkage_precision`, `average`, `windows` |
| Models | `rsa_meeg.mapping.compare`, `partial_compare`, `correlation`, `dynamic`, `glm`, `dynamic_glm`, `searchlight`, `prepare_model` |
| Inference | `rsa_meeg.inference.group`, `condition_permutation`, `bh` |
| Simulation | `rsa_meeg.sim.generate_beta_patterns`, `cortical_perlin_noise` |
| Plots | `rsa_meeg.plot.rdm`, `rsa_meeg.plot.map` |
| Aliases | `+rsa` forwards to the functions above (`rsa.sim`, `rsa.rdm`, `rsa.mapping`, `rsa.stats`, ...) |
