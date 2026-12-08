"""
RSA-MEEG Python Toolbox (version 0.3.0)
=======================================
Representational similarity analysis of MEG and EEG data, with the recommended settings of the RSA-MEEG benchmark
as defaults.

Interface of 0.3 (thin, documented wrappers over the byte-identical v3 analysis functions in `rsa_meeg.v3core`):

- `rsa_meeg.defaults`: the recommended settings as constants, and the table generated from them (`as_table()`).
- `rsa_meeg.source`: source-space searchlight RSA. MEG default: correlation RSA (M1); EEG: set by
  `defaults.EEG_EXPERIMENT_A_OUTCOME`, explicit choice of M1 or crossnobis with diagonal normalisation (M2d) until
  then; companion map: neighbourhood ANOVA map (U3).
- `rsa_meeg.sensor`: sensor and ROI RSA. Default: crossnobis with full normalisation, correlation distance
  reported alongside.
- `rsa_meeg.inference`: sign-flip tests, cluster-mass tests, max-statistic thresholds and benchmark scoring.
- `rsa_meeg.experimental`: MEG+EEG joint readout and fusion helpers (experimental; ExperimentalWarning).
- `rsa_meeg.integrity`: md5/sha256 check of the byte-identical v3 modules.

Modules kept from 0.2 (unchanged): `rsa_meeg.sim`, `rsa_meeg.rdm`, `rsa_meeg.mapping`, `rsa_meeg.stats`.
"""

__version__ = "0.3.0"

import numpy as _np
_np.seterr(divide="ignore", over="ignore", invalid="ignore")

from . import sim, rdm, mapping, stats
from . import defaults, source, sensor, inference, experimental, integrity

__all__ = ["__version__", "sim", "rdm", "mapping", "stats",
           "defaults", "source", "sensor", "inference", "experimental", "integrity"]
