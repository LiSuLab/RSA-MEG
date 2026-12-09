#!/usr/bin/env python3
"""CHK-FIG: does MATLAB griddata 'v4' (FieldTrip's default topoplot interpolation) overshoot the data range?

Own projection of my own sensor values (chk_fig1d_values.npz, chk_fig4c_values.npz); pseudo-points from MNE's own
_GridData (extrapolate='head', border='mean'; not the executor's MATLAB port); biharmonic-spline (v4) interpolation
re-implemented from MATLAB griddata's documented algorithm (Sandwell 1987 Green's function r^2 (ln r - 1));
grid evaluated inside the head-outline disc (radius R = 1.04 x largest sensor radius).
Writes $V/figures/chk_fig/out/chk_v4.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

V = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3"))
OUT = V / "figures/chk_fig/out"


def project(pos):
    A = np.c_[2 * pos, np.ones(len(pos))]
    s = np.linalg.lstsq(A, (pos ** 2).sum(1), rcond=None)[0]
    c = s[:3]
    q = pos - c
    th = np.arccos(np.clip(q[:, 2] / np.linalg.norm(q, axis=1), -1, 1))
    ph = np.arctan2(q[:, 1], q[:, 0])
    return (th / (np.pi / 2))[:, None] * np.c_[np.cos(ph), np.sin(ph)]


def v4(px, py, pv, qx, qy):
    z = px + 1j * py
    d = np.abs(z[:, None] - z[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        g = d ** 2 * (np.log(d) - 1)
    np.fill_diagonal(g, 0)
    w = np.linalg.solve(g, pv)
    q = (qx + 1j * qy).ravel()
    out = np.empty(q.size)
    for i0 in range(0, q.size, 20000):
        dd = np.abs(q[i0:i0 + 20000, None] - z[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            gg = dd ** 2 * (np.log(dd) - 1)
        gg[dd == 0] = 0
        out[i0:i0 + 20000] = gg @ w
    return out


def main():
    from mne.viz.topomap import _GridData
    d1 = np.load(OUT / "chk_fig1d_values.npz")
    d4 = np.load(OUT / "chk_fig4c_values.npz")
    sets = {"eeg_100ms_uV": (d1["pos_eeg"], d1["eeg"]), "mag_100ms_fT": (d1["pos_mag"], d1["mag"]),
            "grad_meanRMS_fT_cm": (d1["pos_grad_site"], d1["mean_of_rms"]), "searchlight_A1_H1": (d4["pos_site"], d4["vsite"])}
    res = {}
    for name, (pos, v) in sets.items():
        xy = project(np.asarray(pos, float))
        v = np.asarray(v, float)
        R = 1.04 * np.hypot(*xy.T).max()
        gd = _GridData(xy, "linear", "head", (0.0, 0.0), (R, R), "mean")
        gd.set_values(v)
        allp = gd.tri.points
        allv = np.asarray(gd.interpolator.values, float).ravel()
        n = len(v)
        assert np.allclose(allp[:n], xy) and np.allclose(allv[:n], v)
        g = np.linspace(-R, R, 401)
        X, Y = np.meshgrid(g, g)
        inside = np.hypot(X, Y) <= R
        o = {"n_sensors": n, "n_pseudo_points_mne": int(len(allp) - n), "data_range": [float(v.min()), float(v.max())]}
        z_with = v4(allp[:, 0], allp[:, 1], allv, X[inside], Y[inside])
        z_without = v4(xy[:, 0], xy[:, 1], v, X[inside], Y[inside])
        lin = LinearNDInterpolator(allp, allv)(X[inside], Y[inside])
        span = v.max() - v.min()
        for tag, z in (("v4_with_mne_pseudo_points", z_with), ("v4_sensors_only", z_without), ("linear_with_pseudo_points", lin)):
            o[tag] = {"grid_range": [float(np.nanmin(z)), float(np.nanmax(z))],
                      "undershoot_frac_of_span": float(max(0, v.min() - np.nanmin(z)) / span),
                      "overshoot_frac_of_span": float(max(0, np.nanmax(z) - v.max()) / span),
                      "frac_grid_outside_data_range": float(np.mean((z < v.min()) | (z > v.max())))}
        # searchlight: spurious negative patch? fraction of the disc below 0 for v4 vs linear
        o["frac_disc_negative"] = {"v4_with": float(np.mean(z_with < 0)), "linear_with": float(np.nanmean(lin < 0)),
                                   "sensors_negative_frac": float(np.mean(v < 0))}
        res[name] = o
    (OUT / "chk_v4.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
