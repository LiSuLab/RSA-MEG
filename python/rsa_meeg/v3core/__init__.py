"""Frozen v3 analysis functions, included byte for byte (`rsa_meeg.v3core`).

The five modules below are byte-identical copies of the analysis code that produced the v3 results; their md5 and
sha256 are listed in `MANIFEST_v3core.json` next to this file, and `rsa_meeg.integrity.verify_v3core()` checks them.

- `simlib.methods`  : cross-validated ANOVA map (U1), classic F, encoding model (U2), searchlight structure and the
                      neighbourhood mean used for the neighbourhood ANOVA map (U3), correlation RSA (M1), crossnobis
                      with full (M2), diagonal (M2d) and no (M2e) normalisation, whole-array sensor crossnobis.
- `simlib.stats`    : exhaustive sign-flip cluster-mass test on a cortical mesh, cluster scoring, peak error.
- `simlib.geometry` : mesh graphs and geodesic distances.
- `real.rsa_core`   : Ledoit-Wolf whitening, time-resolved crossnobis and correlation-distance RDMs, partial Spearman.
- `real.stats_real` : exact sign-flip tests, two-sided cluster-mass tests, Freedman-Lane permutation, noise ceiling,
                      estimation (mean, t-based CI, d_z with noncentral-t CI).

These files are never edited: `rsa_meeg.source`, `rsa_meeg.sensor`, `rsa_meeg.inference` and
`rsa_meeg.experimental` are the documented interface over them. The `__init__.py` files of this sub-package are
new in 0.3.0 and hold no analysis code.
"""
