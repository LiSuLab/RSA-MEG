# Scientific scope, RSA-MEEG 0.3

## What the defaults are for

The 0.3 defaults cover two analyses of MEG and EEG recordings of one participant at a time, followed by group inference:

1. **Source-space searchlight RSA** of single-trial source estimates from a linear inverse (for example minimum-norm or dSPM estimates on a cortical mesh). The searchlight map tells where the geometry of the conditions matches a model; the neighbourhood ANOVA map (U3) beside it tells where the conditions differ at all, with no model.
2. **Sensor and ROI RSA** of epochs over time windows: one sensor type, or the sources of one region of interest, per analysis. The crossnobis RDM with full normalisation is the primary distance and the correlation-distance RDM accompanies it.

Group maps and time courses are tested across participants by sign-flip tests: one-sided tests of a mean, and cluster-mass tests over windows or over the mesh.

## How source-space maps are read

Every linear source estimate is a weighted sum of the true sources, described by the resolution matrix and its point-spread functions (Hauk, Wakeman & Henson 2011; Hauk, Stenroos & Treder 2022). A source-space searchlight therefore reads out condition information from a neighbourhood whose extent is set by the inverse as well as by the searchlight radius. The accompanying paper measures detection and localisation of searchlight maps where the source is known, in simulations on the participants' own head models; `rsa_meeg.inference.score_clusters` and `rsa_meeg.inference.peak_error` are the scoring rules of that benchmark.

## Design requirements

- **Repetitions.** Cross-validated distances and the cross-validated ANOVA map pair different repetitions of each condition. The repetitions are independent recordings of the condition (for example separate runs or playbacks), at least two per condition. The source-space functions take a balanced design, one trial per condition and repetition.
- **Conditions.** The Python sensor and ROI functions take 64 conditions, the design of the story data in the paper; the source-space functions and the MATLAB `rsa_meeg.sensor_rdms` take any number from 3.
- **Missing epochs.** Sensor and ROI functions take a retained-epoch mask; each condition pair needs at least one pair of repetitions in which both conditions are present.
- **Group size.** The sign-flip tests are exact for groups of up to `max_exhaustive` participants (default 16): `signflip_test`, `cluster_test_windows` and `cluster_test_graph` enumerate every sign pattern up to that size and switch to random sign patterns above it. `signflip_cluster_test`, the one-sided cluster-mass test of the simulation benchmark, always enumerates every sign pattern and raises `ValueError` above `max_exhaustive`. The MATLAB `rsa_meeg.signflip_test` is the exact test of the mean, with the same limit (`'MaxExhaustive'`).

## MEG and EEG together

The joint readout of MEG and EEG and the distance-sum fusion of their RDMs are experimental helpers in 0.3 (`rsa_meeg.experimental`). Each modality is whitened with its own residual covariance before the two are combined.

## The analysis functions of the paper

`python/rsa_meeg/v3core/` holds the analysis functions that produced the results of the accompanying paper, byte for byte (`MANIFEST_v3core.json`; `rsa_meeg.integrity.verify_v3core`). The 0.3 interface calls them unchanged, so results computed with the interface and the defaults follow the definitions used in the paper.
