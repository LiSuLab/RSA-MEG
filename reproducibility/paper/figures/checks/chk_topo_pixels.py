#!/usr/bin/env python3
"""CHK-FIG: pixel-level check of the rendered topomap PNGs (Fig 1d, the Fig 1d gradiometer variant, Fig 4c).

Independent of the MATLAB code: own sphere fit + azimuthal-equidistant projection of the sensor positions
(from chk_fig1d_values.npz / chk_fig4c_values.npz, which my own scripts computed from the per-listener sources),
own colour table (matplotlib LinearSegmentedColormap.from_list on the figlib.py hex stops), circle fitted to the
drawn head outline in the PNG. Checks:
  * colours decoded at a ring around each sensor vs the sensor value (identity vs LR / UD / LR+UD flipped sampling)
  * decoded map vs my own linear (Delaunay) interpolation inside the sensor hull
  * no map colour outside the head outline; decoded range inside the outline vs data range
  * sensor dots in the PNG at my projected positions
Usage: python3 chk_topo_pixels.py <fig_out_dir> <data_dir> <out_json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.tri as mtri

SEQ = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#08264f"]   # figlib.py SEQ_BLUE
DIV = ["#0e3d7e", "#1b64be", "#519ced", "#b6d5f8", "#efefef", "#f7c1c1", "#f07a7a", "#d42f30", "#8f1b1c"]   # figlib.py DIV_STOPS
PXMM = 600 / 25.4


def lut(stops):
    return LinearSegmentedColormap.from_list("x", stops, N=256)(np.linspace(0, 1, 256))[:, :3] * 255


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def sphere_fit(p):
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    c = s[:3]
    return c, np.sqrt(s[3] + c @ c)


def project(pos):
    c, r = sphere_fit(pos)
    q = pos - c
    th = np.arccos(np.clip(q[:, 2] / np.linalg.norm(q, axis=1), -1, 1))
    ph = np.arctan2(q[:, 1], q[:, 0])
    xy = (th / (np.pi / 2))[:, None] * np.c_[np.cos(ph), np.sin(ph)]
    return xy, c, r


def fit_circle(img, cx, cy, r0):
    """Algebraic circle fit to dark neutral pixels near the predicted circle; two passes."""
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    dark = (img.max(2) < 110) & ((img.max(2) - img.min(2)) < 25)
    for tol in (0.06, 0.012):
        rr = np.hypot(xx - cx, yy - cy)
        sel = dark & (np.abs(rr - r0) < tol * r0)
        # drop the ears / nose sectors (outside the circle by design): keep pixels whose angle is not near 0, 180, 90 deg
        ang = np.degrees(np.arctan2(-(yy - cy), xx - cx))
        sel &= ~((np.abs(ang) < 20) | (np.abs(np.abs(ang) - 180) < 20) | (np.abs(ang - 90) < 15))
        x, y = xx[sel].astype(float), yy[sel].astype(float)
        A = np.c_[2 * x, 2 * y, np.ones_like(x)]
        s = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)[0]
        cx, cy = s[0], s[1]
        r0 = np.sqrt(s[2] + cx ** 2 + cy ** 2)
    return cx, cy, r0, int(sel.sum())


def decode(pix, L):
    d = np.linalg.norm(pix[:, None, :] - L[None, :, :], axis=2)
    i = d.argmin(1)
    return i, d[np.arange(len(i)), i]


def panel(img, name, xy, vals, clim, stops, cx, cy, rpx, R, ring, ink_r):
    L = lut(stops)
    H, W, _ = img.shape
    out = {"panel": name}
    cxf, cyf, rf, nfit = fit_circle(img, cx, cy, rpx)
    out["circle_predicted_px"] = [cx, cy, rpx]
    out["circle_fitted_px"] = [cxf, cyf, rf]
    out["circle_fit_n_pixels"] = nfit
    s = rf / R                                            # px per layout unit
    px = cxf + s * xy[:, 0]
    py = cyf - s * xy[:, 1]

    def vstep(i):
        return clim[0] + (i + 0.5) / 256 * (clim[1] - clim[0])
    step = (clim[1] - clim[0]) / 256
    # ring sampling around each sensor
    yy, xx = np.mgrid[-ring[1] - 1:ring[1] + 2, -ring[1] - 1:ring[1] + 2]
    rr = np.hypot(xx, yy)
    off = np.c_[xx[(rr >= ring[0]) & (rr <= ring[1])], yy[(rr >= ring[0]) & (rr <= ring[1])]]
    res = {}
    for tag, sx, sy in (("identity", 1, 1), ("LR_flip", -1, 1), ("UD_flip", 1, -1), ("LR_UD_flip", -1, -1)):
        qx = cxf + s * sx * xy[:, 0]
        qy = cyf - s * sy * xy[:, 1]
        dec = []
        for k in range(len(vals)):
            X = np.round(qx[k] + off[:, 0]).astype(int)
            Y = np.round(qy[k] + off[:, 1]).astype(int)
            ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
            p = img[Y[ok], X[ok]].astype(float)
            i, dist = decode(p, L)
            i = i[dist < 10]
            dec.append(np.median(vstep(i)) if i.size >= 5 else np.nan)
        dec = np.array(dec)
        okk = np.isfinite(dec)
        err = np.abs(dec[okk] - vals[okk]) / step
        res[tag] = {"n_sensors_decoded": int(okk.sum()), "pearson_r": float(np.corrcoef(dec[okk], vals[okk])[0, 1]),
                    "median_abs_err_steps": float(np.median(err)), "p95_abs_err_steps": float(np.percentile(err, 95)),
                    "max_abs_err_steps": float(err.max())}
    out["ring_decode_vs_sensor_values"] = res
    # sensor dots present at my projected positions (dark neutral pixel within 2 px of the centre)
    dots = 0
    for k in range(len(vals)):
        X, Y = int(round(px[k])), int(round(py[k]))
        patch = img[Y - 2:Y + 3, X - 2:X + 3].astype(float)
        dots += int((patch.max(2) < 90).any() and ((patch.max(2) - patch.min(2)) < 30).any())
    out["sensor_dots_found_at_projected_positions"] = f"{dots}/{len(vals)}"
    # pixel classes in the head box
    y0, y1 = int(cyf - 1.25 * rf), int(cyf + 1.12 * rf)
    x0, x1 = int(cxf - 1.2 * rf), int(cxf + 1.2 * rf)
    sub = img[y0:y1, x0:x1].astype(float)
    gy, gx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(gx - cxf, gy - cyf)
    chroma = sub.max(2) - sub.min(2)
    outside = rr > rf + 6
    out["outside_outline_non_neutral_pixels(chroma>12)"] = int(np.sum(outside & (chroma > 12)))
    out["outside_outline_pixels_checked"] = int(outside.sum())
    # decoded range inside the outline (pure map colours, away from sensor dots and the outline)
    inside = rr < rf - 6
    near_sensor = np.zeros_like(inside)
    for k in range(len(vals)):
        near_sensor |= np.hypot(gx - px[k], gy - py[k]) < ink_r
    m = inside & ~near_sensor
    pix = sub[m]
    idx, dist = decode(pix, L)
    pure = dist < 3
    di = idx[pure]
    out["inside_pixels_pure_map_colour"] = f"{int(pure.sum())}/{int(m.sum())}"
    out["inside_decoded_range"] = [float(vstep(di.min()) - step / 2), float(vstep(di.max()) + step / 2)]
    out["data_range"] = [float(vals.min()), float(vals.max())]
    out["inside_decoded_bins_below_data_min_bin"] = int(np.sum(di < np.floor((vals.min() - clim[0]) / step) - 1))
    out["inside_decoded_bins_above_data_max_bin"] = int(np.sum(di > np.floor((vals.max() - clim[0]) / step) + 1))
    # decoded map vs own linear interpolation inside the convex hull (identity and flips)
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    lin = mtri.LinearTriInterpolator(tri, vals)
    gxs, gys = gx[m][pure], gy[m][pure]
    dv = vstep(di)
    res2 = {}
    for tag, sx, sy in (("identity", 1, 1), ("LR_flip", -1, 1), ("UD_flip", 1, -1)):
        lx = sx * (gxs - cxf) / s
        ly = sy * -(gys - cyf) / s
        li = np.asarray(lin(lx, ly).filled(np.nan))
        ok = np.isfinite(li)
        res2[tag] = {"n_pixels": int(ok.sum()), "pearson_r": float(np.corrcoef(li[ok], dv[ok])[0, 1]),
                     "median_abs_diff_steps": float(np.median(np.abs(li[ok] - dv[ok])) / step)}
    out["decoded_map_vs_own_linear_interp_in_hull"] = res2
    # orientation facts from the positions
    out["layout_n_beyond_equator"] = int(np.sum(np.hypot(*xy.T) > 1))
    out["layout_max_radius"] = float(np.hypot(*xy.T).max())
    out["R_used_1.04x"] = float(R)
    out["fitted_radius_vs_predicted_ratio"] = float(rf / rpx)
    return out


def main():
    figdir, datadir, outp = map(Path, sys.argv[1:4])
    d1 = np.load(datadir / "chk_fig1d_values.npz")
    d4 = np.load(datadir / "chk_fig4c_values.npz")
    j1 = json.loads((datadir / "chk_fig1d.json").read_text())
    res = {"inputs_md5": {}}
    # Fig 1d main and variant
    f = figdir / "fig1d_proto.png"
    res["inputs_md5"][f.name] = md5(f)
    img = np.asarray(Image.open(f).convert("RGB"))
    W, H = img.shape[1] / PXMM, img.shape[0] / PXMM
    res["fig1d_png_mm"] = [W, H]
    panels = [("grad_rms_of_ga", d1["pos_grad_site"], d1["rms_of_ga"], "seq"),
              ("mag", d1["pos_mag"], d1["mag"], "div"),
              ("eeg", d1["pos_eeg"], d1["eeg"], "div")]
    out = []
    for j, (name, pos, v, kind) in enumerate(panels):
        xy, c, r = project(np.asarray(pos, float))
        R = 1.04 * np.hypot(*xy.T).max()
        clim = [0.0, float(v.max())] if kind == "seq" else [-float(np.abs(v).max()), float(np.abs(v).max())]
        x_mm = 3 + j * 29
        cx = (x_mm + 12) * PXMM
        cy = (9.5 + 1.18 / 2.24 * 24) * PXMM
        rpx = 24 / 2.24 * PXMM
        o = panel(img, name, xy, np.asarray(v, float), clim, SEQ if kind == "seq" else DIV, cx, cy, rpx, R, (7, 10), 6)
        o["clim_used_by_me"] = clim
        o["sphere_centre_mm"] = c.tolist(); o["sphere_radius_mm"] = float(r)
        # left/right facts: decoded value left vs right half
        out.append(o)
    res["fig1d"] = out
    f = figdir / "fig1d_grad_variant_mean_of_listener_rms.png"
    res["inputs_md5"][f.name] = md5(f)
    img = np.asarray(Image.open(f).convert("RGB"))
    xy, c, r = project(np.asarray(d1["pos_grad_site"], float))
    R = 1.04 * np.hypot(*xy.T).max()
    v = np.asarray(d1["mean_of_rms"], float)
    o = panel(img, "grad_variant_mean_of_listener_rms", xy, v, [0.0, float(v.max())], SEQ,
              15 * PXMM, (9.5 + 1.18 / 2.24 * 24) * PXMM, 24 / 2.24 * PXMM, R, (7, 10), 6)
    # would the variant PNG match the rms-of-GA values better? (wrong-definition test)
    o2 = panel(img, "grad_variant_decoded_against_rms_of_ga", xy, np.asarray(d1["rms_of_ga"], float), [0.0, float(v.max())], SEQ,
               15 * PXMM, (9.5 + 1.18 / 2.24 * 24) * PXMM, 24 / 2.24 * PXMM, R, (7, 10), 6)
    res["fig1d_variant"] = o
    res["fig1d_variant_vs_wrong_definition"] = o2["ring_decode_vs_sensor_values"]["identity"]
    # Fig 4c
    f = figdir / "fig4c_proto.png"
    res["inputs_md5"][f.name] = md5(f)
    img = np.asarray(Image.open(f).convert("RGB"))
    xy, c, r = project(np.asarray(d4["pos_site"], float))
    R = 1.04 * np.hypot(*xy.T).max()
    v = np.asarray(d4["vsite"], float)
    m = float(np.abs(v).max())
    o = panel(img, "fig4c", xy, v, [-m, m], DIV, 23 * PXMM, (6 + 1.18 / 2.24 * 38) * PXMM, 38 / 2.24 * PXMM, R, (14, 18), 13)
    # highlighted rings at my cluster sites: dark ring pixels at radius ~10.8 px around each site
    s = o["circle_fitted_px"][2] / R
    cxf, cyf = o["circle_fitted_px"][:2]
    hl = np.asarray(d4["hl"], bool)
    ringhits = []
    for k in range(len(v)):
        X0, Y0 = cxf + s * xy[k, 0], cyf - s * xy[k, 1]
        ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        X = np.round(X0 + 10.8 * np.cos(ang)).astype(int)
        Y = np.round(Y0 + 10.8 * np.sin(ang)).astype(int)
        p = img[Y, X].astype(float)
        ringhits.append(float(np.mean(p.max(1) < 110)))
    ringhits = np.array(ringhits)
    o["ring_dark_fraction_cluster_sites_min"] = float(ringhits[hl].min())
    o["ring_dark_fraction_other_sites_max"] = float(ringhits[~hl].max())
    o["highlight_detected_equals_cluster_sites"] = bool(np.array_equal(ringhits > 0.5, hl))
    o["n_highlight_detected"] = int(np.sum(ringhits > 0.5))
    res["fig4c"] = o
    Path(outp).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
