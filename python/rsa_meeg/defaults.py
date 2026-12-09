"""Recommended analysis settings of rsa_meeg 0.3 (`rsa_meeg.defaults`).

The constants in this module are the toolbox defaults. The functions in `rsa_meeg.source` and `rsa_meeg.sensor`
read them, and `as_table()` turns them into the table of recommended settings, so the table always matches the
code:

    python -m rsa_meeg.defaults                      # Markdown table
    python -m rsa_meeg.defaults --json               # the same rows as JSON
    python -m rsa_meeg.defaults --write-docs docs    # regenerate docs/defaults_table.json and docs/DEFAULTS.md

Method names (fixed): cross-validated ANOVA map (U1), neighbourhood ANOVA map (U3), encoding model (U2),
correlation RSA (M1), crossnobis with diagonal normalisation (M2d), crossnobis with full normalisation (M2).

The EEG source-space searchlight method is set by one constant, `EEG_EXPERIMENT_A_OUTCOME`, from the EEG readout
of Experiment A of the RSA-MEEG benchmark. In 0.3.0 it is "M2d": EEG source-space searchlights use crossnobis with
diagonal normalisation by default, and correlation RSA stays available with method="M1". Accepted values:

    "M1" or "M2d"                     that method is the EEG default
    "pending", "undetermined", "tie"  EEG searchlights name their method in each call

For "pending", "undetermined" and "tie", an EEG source-space searchlight takes an explicit `method` argument
("M1" or "M2d") and raises `EEGMethodRequired` without one.
"""
from __future__ import annotations

import json
import sys
from typing import Dict, List, Optional

VERSION = "0.3.0"

# ---------------------------------------------------------------------------------------------------------------
# The EEG source-space searchlight default: one constant, set from Experiment A of the RSA-MEEG benchmark.
# Allowed values: "M1", "M2d", "pending", "undetermined", "tie".
EEG_EXPERIMENT_A_OUTCOME = "M2d"
# ---------------------------------------------------------------------------------------------------------------

EEG_OUTCOMES = ("pending", "M1", "M2d", "undetermined", "tie")

METHOD_NAMES: Dict[str, str] = {
    "U1": "cross-validated ANOVA map",
    "U2": "encoding model",
    "U3": "neighbourhood ANOVA map",
    "M1": "correlation RSA",
    "M2d": "crossnobis with diagonal normalisation",
    "M2e": "crossnobis without normalisation",
    "M2": "crossnobis with full normalisation",
}

MODALITIES = ("meg", "eeg")

# Source-space searchlight RSA: the method per modality (EEG: see eeg_source_default()).
MEG_SOURCE_SEARCHLIGHT_METHOD = "M1"
SOURCE_SEARCHLIGHT_METHODS = ("M1", "M2d", "M2e")   # the methods a source-space searchlight accepts
# Model-free companion map computed with every source-space searchlight.
SOURCE_COMPANION_MAP = {"meg": "U3", "eeg": "U3"}
# Crossnobis inside source-space searchlights: diagonal normalisation (M2d). Full normalisation is the sensor/ROI setting.
SOURCE_CROSSNOBIS_NORMALISATION = "diagonal"
# Sensor and ROI tests: crossnobis with full normalisation, with the correlation distance reported alongside.
SENSOR_ROI_DISTANCE = "crossnobis"
SENSOR_ROI_NORMALISATION = "full"
SENSOR_ROI_ALSO_REPORT = ("correlation",)
# Helpers flagged experimental in code (ExperimentalWarning), docstrings and documentation.
EXPERIMENTAL_HELPERS = ("rsa_meeg.experimental.joint_whitened_data", "rsa_meeg.experimental.distance_sum_fusion",
                        "rsa_meeg.experimental.fusion_rdms")


class EEGMethodRequired(ValueError):
    """Raised when an EEG source-space searchlight is called without `method` while EEG_EXPERIMENT_A_OUTCOME is
    "pending", "undetermined" or "tie"."""


def eeg_source_default(outcome: Optional[str] = None) -> Optional[str]:
    """The EEG source-space searchlight method for an Experiment A outcome (default: the module constant).
    Returns "M1" or "M2d", or None when the call needs an explicit method."""
    o = EEG_EXPERIMENT_A_OUTCOME if outcome is None else outcome
    if o not in EEG_OUTCOMES:
        raise ValueError(f"EEG_EXPERIMENT_A_OUTCOME must be one of {EEG_OUTCOMES}, got {o!r}")
    return o if o in ("M1", "M2d") else None


def source_default(modality: str, outcome: Optional[str] = None) -> Optional[str]:
    """Default source-space searchlight method for 'meg' or 'eeg' (None: explicit method required)."""
    m = _modality(modality)
    return MEG_SOURCE_SEARCHLIGHT_METHOD if m == "meg" else eeg_source_default(outcome)


def resolve_source_method(modality: str, method: Optional[str] = None, outcome: Optional[str] = None) -> str:
    """The method a source-space searchlight uses: the explicit `method`, else the modality default.

    An explicit method may be 'M1', 'M2d' or 'M2e' (crossnobis without normalisation). Raises EEGMethodRequired for
    EEG without `method` when the outcome is not 'M1' or 'M2d', and ValueError for full normalisation ("M2") or an
    unknown method."""
    m = _modality(modality)
    if method is not None:
        if method == "M2" or method == "full":
            raise ValueError("Source-space searchlights use crossnobis with diagonal normalisation (method='M2d'). "
                             "Crossnobis with full normalisation is the sensor and ROI default: "
                             "rsa_meeg.sensor.sensor_rdms().")
        if method not in SOURCE_SEARCHLIGHT_METHODS:
            raise ValueError(f"method must be one of {SOURCE_SEARCHLIGHT_METHODS} "
                             f"({METHOD_NAMES['M1']}, {METHOD_NAMES['M2d']}, {METHOD_NAMES['M2e']}), got {method!r}")
        return method
    d = source_default(m, outcome)
    if d is None:
        o = EEG_EXPERIMENT_A_OUTCOME if outcome is None else outcome
        raise EEGMethodRequired(
            "EEG source-space searchlights take an explicit method in rsa_meeg "
            f"{VERSION} (EEG default status: {o!r}). Call with method='M1' ({METHOD_NAMES['M1']}) or "
            f"method='M2d' ({METHOD_NAMES['M2d']}).")
    return d


def _modality(modality: str) -> str:
    m = str(modality).lower()
    if m not in MODALITIES:
        raise ValueError(f"modality must be 'meg' or 'eeg', got {modality!r}")
    return m


def _label(code: str) -> str:
    return f"{METHOD_NAMES[code]} ({code})"


def as_table(outcome: Optional[str] = None) -> List[Dict[str, str]]:
    """The recommended settings as rows: setting, MEG, EEG, Python parameter, MATLAB parameter.

    Every cell is built from the constants of this module, so the table always describes the code."""
    o = EEG_EXPERIMENT_A_OUTCOME if outcome is None else outcome
    eeg = eeg_source_default(o)
    if eeg is None:
        eeg_cell = f"explicit choice: {_label('M1')} or {_label('M2d')} (EEG default status: {o})"
    else:
        eeg_cell = _label(eeg)
    norm = SOURCE_CROSSNOBIS_NORMALISATION
    also = ", ".join(SENSOR_ROI_ALSO_REPORT)
    sensor_cell = (f"{SENSOR_ROI_DISTANCE} with {SENSOR_ROI_NORMALISATION} normalisation; {also} distance "
                   f"reported alongside")
    return [
        {"setting": "Source-space searchlight RSA",
         "MEG": _label(source_default("meg", o)),
         "EEG": eeg_cell,
         "python": "rsa_meeg.source.searchlight_rsa(Y, sl, model_rdm, modality=..., method=None)",
         "matlab": "rsa_meeg.source_searchlight(Y, neighbourhoods, model_rdm, 'Modality', ...)"},
        {"setting": "Model-free companion map",
         "MEG": _label(SOURCE_COMPANION_MAP["meg"]),
         "EEG": _label(SOURCE_COMPANION_MAP["eeg"]),
         "python": "returned by searchlight_rsa() as 'companion' (companion=True)",
         "matlab": "returned by rsa_meeg.source_searchlight as out.companion"},
        {"setting": "Crossnobis normalisation in source-space searchlights",
         "MEG": f"{norm} ({'M2d'})",
         "EEG": f"{norm} ({'M2d'})",
         "python": "method='M2d'; method='M2e' gives crossnobis without normalisation; method='M2' raises ValueError",
         "matlab": "'Method','M2d'; 'Method','M2e' gives crossnobis without normalisation; "
                   "'Method','M2' raises rsa_meeg:defaults:FullNormalisationInSource"},
        {"setting": "Sensor and ROI tests",
         "MEG": sensor_cell,
         "EEG": sensor_cell,
         "python": "rsa_meeg.sensor.sensor_rdms(X, mask, windows) returns both RDM sets",
         "matlab": "rsa_meeg.sensor_rdms(X, mask, windows) returns both RDM sets"},
        {"setting": "MEG+EEG joint readout and fusion",
         "MEG": "experimental",
         "EEG": "experimental",
         "python": "rsa_meeg.experimental (ExperimentalWarning)",
         "matlab": "rsa_meeg.experimental_distance_sum_fusion (warning rsa_meeg:experimental)"},
    ]


COLUMNS = ("setting", "MEG", "EEG", "python", "matlab")


def as_markdown(outcome: Optional[str] = None) -> str:
    rows = as_table(outcome)
    head = ["Setting", "MEG", "EEG", "Python", "MATLAB"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        out.append("| " + " | ".join(r[c].replace("|", "\\|") for c in COLUMNS) + " |")
    return "\n".join(out) + "\n"


def as_json(outcome: Optional[str] = None) -> str:
    o = EEG_EXPERIMENT_A_OUTCOME if outcome is None else outcome
    return json.dumps({"rsa_meeg_version": VERSION, "eeg_experiment_a_outcome": o, "columns": list(COLUMNS),
                       "rows": as_table(o)}, indent=1, ensure_ascii=True) + "\n"


DOCS_BEGIN = "<!-- BEGIN GENERATED TABLE: python -m rsa_meeg.defaults -->"
DOCS_END = "<!-- END GENERATED TABLE -->"


def write_docs(docs_dir) -> None:
    """Regenerate docs/defaults_table.json and the table block of docs/DEFAULTS.md (between DOCS_BEGIN and
    DOCS_END) from the constants of this module."""
    from pathlib import Path
    d = Path(docs_dir)
    md = d / "DEFAULTS.md"
    text = md.read_text()
    if text.count(DOCS_BEGIN) != 1 or text.count(DOCS_END) != 1 or text.index(DOCS_BEGIN) > text.index(DOCS_END):
        raise ValueError(f"{md} must contain one {DOCS_BEGIN} ... {DOCS_END} block")
    head, rest = text.split(DOCS_BEGIN)
    _, tail = rest.split(DOCS_END)
    md.write_text(head + DOCS_BEGIN + "\n" + as_markdown() + DOCS_END + tail)
    (d / "defaults_table.json").write_text(as_json())


def main(argv=None):
    """python -m rsa_meeg.defaults [--json | --write-docs DOCS_DIR]"""
    argv = sys.argv[1:] if argv is None else argv
    if "--write-docs" in argv:
        write_docs(argv[argv.index("--write-docs") + 1])
    else:
        sys.stdout.write(as_json() if "--json" in argv else as_markdown())


if __name__ == "__main__":
    main()
