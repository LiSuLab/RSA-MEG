#!/usr/bin/env python3
"""CHK-FIG: measure the head-outline radius / farthest sensor-dot radius in the topomap PNGs (rule: 1.04).
Dot centroids are measured in the PNG (dark neutral pixels in a 13x13 window around my projected position);
circle from chk_topo_pixels.json. Usage: python3 chk_outline_ratio.py <fig_out_dir> <data_dir>"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chk_topo_pixels as tp
figdir, datadir = map(Path, sys.argv[1:3])
J = json.loads((datadir / "chk_topo_pixels.json").read_text())
d1 = np.load(datadir / "chk_fig1d_values.npz"); d4 = np.load(datadir / "chk_fig4c_values.npz")
jobs = [("fig1d_proto.png", J["fig1d"][0], d1["pos_grad_site"]), ("fig1d_proto.png", J["fig1d"][1], d1["pos_mag"]),
        ("fig1d_proto.png", J["fig1d"][2], d1["pos_eeg"]), ("fig4c_proto.png", J["fig4c"], d4["pos_site"])]
out = {}
for fn, o, pos in jobs:
    img = np.asarray(Image.open(figdir / fn).convert("RGB")).astype(float)
    xy, _, _ = tp.project(np.asarray(pos, float))
    R = 1.04 * np.hypot(*xy.T).max()
    cx, cy, rf = o["circle_fitted_px"]
    s = rf / R
    rad = []
    for k in range(len(xy)):
        X0, Y0 = int(round(cx + s * xy[k, 0])), int(round(cy - s * xy[k, 1]))
        w = img[Y0 - 6:Y0 + 7, X0 - 6:X0 + 7]
        m = (w.max(2) < 90) & ((w.max(2) - w.min(2)) < 30)
        yy, xx = np.nonzero(m)
        mx, my = X0 - 6 + xx.mean(), Y0 - 6 + yy.mean()
        rad.append(np.hypot(mx - cx, my - cy))
    rad = np.array(rad)
    out[o["panel"]] = {"outline_radius_px": rf, "max_dot_radius_px": float(rad.max()), "ratio": float(rf / rad.max())}
print(json.dumps(out, indent=1))
(datadir / "chk_outline_ratio.json").write_text(json.dumps(out, indent=1))
