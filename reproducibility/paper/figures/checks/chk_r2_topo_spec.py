#!/usr/bin/env python3
"""CHK-FIG round 2: vector items of the topomap specs (what mv4_compose.py draws) vs my own projection.
For each panel: circle fitted to the spec's head-outline polyline (mm); my sphere fit + azimuthal-equidistant projection
(chk_topo_pixels.project) of my sensor positions scaled by r_mm / (1.04 x my largest sensor radius); distance of every
spec marker to my predicted position (identity and left-right / up-down mirrored); outline / farthest-marker ratio;
raster rectangle centred on the outline; Fig 4c ring markers = my cluster sites; colour-bar limits = my limits.
Usage: python3 chk_r2_topo_spec.py <spec_dir> <data_dir_with_my_npz> <out_json>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chk_topo_pixels as tp  # noqa: E402


def circle_fit(P):
    A = np.c_[2 * P, np.ones(len(P))]
    s = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    c = s[:2]
    r = np.sqrt(s[2] + c @ c)
    return c, r, float(np.abs(np.hypot(*(P - c).T) - r).max())


def match(pred, got):
    d = np.hypot(pred[:, None, 0] - got[None, :, 0], pred[:, None, 1] - got[None, :, 1])
    j = d.argmin(1)
    return d[np.arange(len(pred)), j], j


def panel(items, pos, vals, kind, expect_ring=None):
    img = [it for it in items if it["type"] == "image"][0]
    lines = [it for it in items if it["type"] == "lines"]
    outline = max(lines, key=lambda it: sum(len(p) for p in it["polylines"]))
    P = np.vstack([np.asarray(p, float).reshape(-1, 2) for p in outline["polylines"]])
    c, r_mm, resid = circle_fit(P)
    xy, _, _ = tp.project(np.asarray(pos, float))
    rmax = np.hypot(*xy.T).max()
    R = 1.04 * rmax
    s = r_mm / R
    out = {"outline_centre_mm": c.tolist(), "outline_radius_mm": float(r_mm), "outline_fit_max_resid_mm": resid,
           "mm_per_layout_unit": float(s)}
    x, y, w, h = img["rect"]
    out["raster_rect_centre_minus_outline_centre_mm"] = [x + w / 2 - c[0], y + h / 2 - c[1]]
    out["raster_half_width_over_outline_radius"] = float((w / 2) / r_mm)
    mk = [it for it in items if it["type"] == "markers"]
    allm = np.vstack([np.asarray(m["xy"], float).reshape(-1, 2) for m in mk if m["face"] != "none"])
    res = {}
    for tag, sx, sy in (("identity", 1, 1), ("LR_mirror", -1, 1), ("UD_mirror", 1, -1)):
        pred = np.c_[c[0] + s * sx * xy[:, 0], c[1] - s * sy * xy[:, 1]]
        d, j = match(pred, allm)
        res[tag] = {"max_mm": float(d.max()), "median_mm": float(np.median(d)), "n_within_0.05mm": int(np.sum(d < 0.05)),
                    "one_to_one": bool(len(set(j.tolist())) == len(j))}
    out["sensor_markers_vs_my_projection"] = res
    out["n_filled_markers"] = int(len(allm))
    rm = np.hypot(*(allm - c).T).max()
    out["outline_over_farthest_marker"] = float(r_mm / rm)
    if expect_ring is not None:
        ring = [m for m in mk if m["face"] == "none"][0]
        rxy = np.asarray(ring["xy"], float).reshape(-1, 2)
        pred = np.c_[c[0] + s * xy[:, 0], c[1] - s * xy[:, 1]]
        d, j = match(rxy, pred)
        got = np.zeros(len(pred), bool)
        got[j[d < 0.05]] = True
        out["ring_markers_n"] = int(len(rxy))
        out["ring_markers_max_dist_to_a_site_mm"] = float(d.max())
        out["ring_sites_equal_my_cluster_sites"] = bool(np.array_equal(got, expect_ring))
        out["ring_marker_size_pt"] = ring["size"]
    cb = [it for it in items if it["type"] == "colorbar"][0]
    v = np.asarray(vals, float)
    exp = [0.0, float(v.max())] if kind == "seq" else [-float(np.abs(v).max()), float(np.abs(v).max())]
    out["colorbar"] = {"clim": cb["clim"], "my_clim": exp, "clim_rel_diff": float(np.max(np.abs(np.array(cb["clim"]) - exp)) / np.abs(exp).max()),
                       "ticks": cb["ticks"], "ticklabels": cb["ticklabels"], "label": cb["label"],
                       "ticks_inside_clim": bool(all(cb["clim"][0] - 1e-12 <= t <= cb["clim"][1] + 1e-12 for t in np.atleast_1d(cb["ticks"]))),
                       "symmetric": bool(abs(cb["clim"][0] + cb["clim"][1]) < 1e-12 * abs(cb["clim"][1]))}
    return out


def split(items):
    """split a spec's items into panels: a panel starts at each image item"""
    out, cur = [], None
    for it in items:
        if it["type"] == "image":
            cur = [it]
            out.append(cur)
        elif cur is not None:
            cur.append(it)
    return out


def main():
    sd, dd, outp = map(Path, sys.argv[1:4])
    d1 = np.load(dd / "chk_fig1d_values.npz")
    d4 = np.load(dd / "chk_fig4c_values.npz")
    res = {}
    s = json.loads((sd / "fig1d_proto.json").read_text())
    P = split(s["items"])
    res["fig1d_grad_mean_of_rms"] = panel(P[0], d1["pos_grad_site"], d1["mean_of_rms"], "seq")
    res["fig1d_mag"] = panel(P[1], d1["pos_mag"], d1["mag"], "div")
    res["fig1d_eeg"] = panel(P[2], d1["pos_eeg"], d1["eeg"], "div")
    s = json.loads((sd / "fig1d_grad_variant_rms_of_grand_average.json").read_text())
    res["fig1d_variant_rms_of_ga"] = panel(split(s["items"])[0], d1["pos_grad_site"], d1["rms_of_ga"], "seq")
    s = json.loads((sd / "fig4c_proto.json").read_text())
    res["fig4c"] = panel(split(s["items"])[0], d4["pos_site"], d4["vsite"], "div", expect_ring=np.asarray(d4["hl"], bool))
    Path(outp).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, json.dumps(v)[:900])


if __name__ == "__main__":
    main()
