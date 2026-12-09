"""CHK-SIM spot check of the bit-identity claim from the stored QC files (v3 single-modality path vs q2 runner path)."""
import json, sys
from pathlib import Path
import numpy as np
QC = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3/sim/q2mod/qc"))
out = {}
for f in sorted(QC.glob("v3path_*.npz")):
    g = QC / f.name.replace("v3path_", "q2path_")
    a, b = np.load(f), np.load(g)
    ro = "MEG" if "_meg_" in f.name else "EEG"
    r = {}
    for m in ("F", "U1", "U2", "M1", "M2d"):
        r[m] = bool(np.array_equal(a[f"g|MNE|{m}|20"], b[f"g|{ro}|{m}"]))
    r["sensor_U1ch_max"] = bool(np.array_equal(a["sensor|U1ch_max"], b[f"sensor|{ro}|U1ch_max"]))
    r["sensor_CN"] = bool(np.array_equal(a["sensor|CN_true_group"], b[f"sensor|{ro}|CN_group"]))
    r["q2_JOINT_differs_from_single"] = bool(not np.array_equal(b[f"g|JOINT|M1"], b[f"g|{ro}|M1"]))
    out[f.name] = r
    print(f.name, r)
json.dump(out, open(sys.argv[1], "w"), indent=1)
