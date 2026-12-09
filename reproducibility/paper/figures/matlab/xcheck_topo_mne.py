#!/usr/bin/env python3
"""xcheck_topo_mne.py -- matlab_v4 figure prototypes, cross-check (a) of the FieldTrip topographies
(Fig 1d, Fig 4c) with MNE-Python 1.10 (EXEC-FIG, 2026-12-08).

Independent of the MATLAB code path: the stored v3 arrays are read directly from
real/results/group/sensor_searchlight_and_topo.npz and group_sensor_sl.json, rebuilt as MNE Evoked objects,
and compared with what the MATLAB prototypes plotted (work/fig1d_values.mat, work/fig4c_values.mat) and with
the rendered PNGs (out/fig1d_proto.png, out/fig4c_proto.png, out/fig1d_grad_variant_rms_of_grand_average.png;
composed by mv4_compose.py from the MATLAB rasters and vector items, 2026-12-08 rework).
Fig 1d gradiometers (lead decision MINOR-1): primary panel = mean over listeners of each listener's pair RMS,
checked against MNE's own merge (_merge_ch_data) applied to every listener's evoked field, then averaged;
variant file = pair RMS of the grand-average field, checked against MNE's merge of the grand-average Evoked.

Checks (all numbers below are written to out/xcheck_topo_mne.json):
 1 values    MNE's own channel selection and gradiometer merge (_prepare_topomap_plot + _merge_ch_data, RMS of
             each planar pair) on the full grand-average Evoked at the sample nearest 0.100 s, times MNE's
             display scalings (grad 1e13 fT/cm, mag 1e15 fT, EEG 1e6 uV), vs the value MATLAB plotted at the
             same sensor (matched by name). Searchlight: value of the first gradiometer of each pair vs MATLAB.
 2 projection MNE _auto_topomap_coords (to_sphere, the azimuthal-equidistant projection) about the MATLAB
             fitted sphere vs the FieldTrip layout: azimuth identical; MNE's radius equals the FieldTrip radius
             times the sensor's own distance from the sphere centre (MNE's convention).
 3 orientation (i) MNE Vectorview selections: Left-* sensors at x < 0, Right-* at x > 0, frontal above
             (y greater than) occipital; (ii) EEG: sign of the 2-D x and y equals the sign of the head-frame
             3-D x and y relative to the sphere centre (+x right, +y nasion); (iii) MNE's default
             Evoked.plot_topomap layout vs the MATLAB layout: correlation of x and of y, sign agreement.
 4 interpolation  MNE pseudo-points (_get_extra_points, 'head', border 'mean') on the MATLAB layout vs the
             MATLAB port (mv4_topo_extra); mne.viz.plot_topomap on the MATLAB positions and outline radius
             (image_interp 'linear') vs the MATLAB grid ('natural'), inside the sensors' convex hull.
 5 rendered pixels  PNG pixels of each map decoded through the colour table vs the MATLAB grid at the same
             position (away from sensor markers and the outline); the same comparison with the grid flipped
             up-down and left-right must fit worse (guards against a flipped raster). The 600-dpi PNG is a
             resampled preview of the ~670-dpi raster, so the criterion allows the adjacent grid cell (<= 0.04 mm);
             the strict same-cell fraction is reported too.
 6 raster      the lossless raster embedded in the PDF (work/rasters/<stem>__<panel>.png, pixel-identical to the PDF
             image per chk_pdf_images_v2.py) holds exactly the colour-table colour of every MATLAB grid value
             (white outside the outline).
Also renders the same data with MNE Evoked.plot_topomap (MNE default layout, MATLAB colour limits and palette)
to out/xcheck_mne_fig1d.png and out/xcheck_mne_fig4c.png, with mne.viz.plot_topomap on the FieldTrip layout to
out/xcheck_mne_on_ft_layout_fig{1d,4c}.png, and side-by-side comparisons out/compare_fig1d.png,
out/compare_fig4c.png (v3 panel | MNE default | MNE on the FieldTrip layout | MATLAB).

Run: cd $M/code && OMP_NUM_THREADS=2 nice -n 10 $R/venv/bin/python -I xcheck_topo_mne.py
"""
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import Delaunay, cKDTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

import mne  # noqa: E402
from mne.channels.layout import _auto_topomap_coords, _merge_ch_data  # noqa: E402
from mne.viz.topomap import _get_extra_points, _GridData, _prepare_topomap_plot  # noqa: E402

ROOT = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = ROOT / "revision_20261204_v3"
MV4 = V / "figures" / "matlab_v4"
WORK, OUT, CODE = MV4 / "work", MV4 / "out", MV4 / "code"
IN = {
    "topo_npz": V / "real" / "results" / "group" / "sensor_searchlight_and_topo.npz",
    "sl_json": V / "real" / "results" / "group" / "group_sensor_sl.json",
    "times_npz": V / "real" / "results" / "C2C6_example_E9.npz",
    "cfgA": V / "figures" / "inputs" / "config_A.json",
    "fig1d_values": WORK / "fig1d_values.mat",
    "fig4c_values": WORK / "fig4c_values.mat",
    "fig1d_png": OUT / "fig1d_proto.png",
    "fig1d_variant_png": OUT / "fig1d_grad_variant_rms_of_grand_average.png",
    "fig4c_png": OUT / "fig4c_proto.png",
    "figlib": V / "figures" / "code" / "figlib.py",
    "mv4_style": CODE / "mv4_style.m",
    "v3_fig1": V / "figures" / "out" / "Fig1.png",
    "v3_fig4": V / "figures" / "out" / "Fig4.png",
}
# display crops of the v3 panels for the side-by-side composites only (pixels of the 300-dpi v3 PNGs)
V3_CROP = {"fig1d": (1390, 1110, 2125, 1520), "fig4c": (1290, 1010, 2125, 1540)}
SCALE = {"grad": 1e13, "mag": 1e15, "eeg": 1e6}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def palettes():
    """Colour stops from figlib.py and from mv4_style.m; they must agree. LUT = MATLAB mv4_cmap (n = 256)."""
    fl = IN["figlib"].read_text()
    ms = IN["mv4_style"].read_text()
    out = {}
    for py_name, m_name in (("SEQ_BLUE", "seq_stops"), ("DIV_STOPS", "div_stops")):
        a = re.findall(r"#[0-9a-fA-F]{6}", re.search(py_name + r"\s*=\s*\[(.*?)\]", fl).group(1))
        b = re.findall(r"#[0-9a-fA-F]{6}", re.search(r"S\." + m_name + r"\s*=\s*\{(.*?)\}", ms).group(1))
        assert a == b, (py_name, a, b)
        rgb = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in a])
        x = np.linspace(0, 1, len(a))
        xi = np.linspace(0, 1, 256)
        lut = np.stack([np.interp(xi, x, rgb[:, k]) for k in range(3)], 1)
        mpl = LinearSegmentedColormap.from_list(py_name, a)(xi)[:, :3]
        out[py_name] = {"stops": a, "lut": lut, "lut_vs_matplotlib_maxdiff": float(np.abs(lut - mpl).max()),
                        "cmap": LinearSegmentedColormap.from_list(py_name, a, N=256)}
    return out


def loadmat(p):
    return sio.loadmat(p, squeeze_me=True, struct_as_record=False, simplify_cells=True)


def strs(a):
    return [str(x) for x in np.atleast_1d(a)]


def evoked(names, pos_mm, kind, data, times):
    info = mne.create_info(list(names), sfreq=float(1.0 / np.median(np.diff(times))), ch_types=kind)
    with info._unlock():
        for i, ch in enumerate(info["chs"]):
            ch["loc"][:3] = pos_mm[i] / 1000.0
    ev = mne.EvokedArray(np.asarray(data, float), info, tmin=float(times[0]), verbose=False)
    assert np.allclose(ev.times, times, atol=1e-9)
    return ev


def pixel_decode(png, figure_mm, axes_mm, R, xi, yi, Zi, clim, lut, pos2, highlight):
    """Decode the map pixels of a rendered PNG through the LUT and compare with the MATLAB grid."""
    im = np.asarray(Image.open(png).convert("RGB"), float) / 255
    H, W = im.shape[:2]
    ppm_x, ppm_y = W / figure_mm[0], H / figure_mm[1]
    x0, top, d, _ = axes_mm
    span = 2.24 * R  # axes limits: x [-1.12 R, 1.12 R], y [-1.06 R, 1.18 R], equal aspect, square axes
    XX, YY = np.meshgrid(xi, yi)
    rr = np.hypot(XX, YY)
    mm_per_unit = d / span
    sel = np.zeros(XX.shape, bool)
    sel[::3, ::3] = True
    dmin = np.full(XX.shape, np.inf)
    dmin[sel] = cKDTree(pos2).query(np.c_[XX[sel], YY[sel]])[0]
    excl = 0.9 / mm_per_unit if np.any(highlight) else 0.5 / mm_per_unit   # marker radius + margin (mm -> layout units)
    ok = sel & np.isfinite(Zi) & (rr < 0.95 * R) & (dmin > excl)
    u = (x0 + (XX[ok] + 1.12 * R) * mm_per_unit) * ppm_x
    v = (top + (1.18 * R - YY[ok]) * mm_per_unit) * ppm_y
    px = im[np.clip(np.floor(v).astype(int), 0, H - 1), np.clip(np.floor(u).astype(int), 0, W - 1)]
    idx = np.argmin(((px[:, None, :] - lut[None]) ** 2).sum(-1), axis=1)
    step = (clim[1] - clim[0]) / lut.shape[0]
    dec = clim[0] + (idx + 0.5) * step
    res = {"n_pixels": int(ok.sum()), "px_per_mm": [ppm_x, ppm_y], "lut_step": step}
    for name, Z in (("as_rendered", Zi), ("flipped_up_down", Zi[::-1, :]), ("flipped_left_right", Zi[:, ::-1])):
        z = Z[ok]
        good = np.isfinite(z)
        err = np.abs(dec[good] - z[good])
        res[name] = {"frac_within_2_lut_steps": float(np.mean(err <= 2 * step)),
                     "median_abs_err_in_lut_steps": float(np.median(err) / step),
                     "pearson_r": float(np.corrcoef(dec[good], z[good])[0, 1])}
    # The 600-dpi PNG is a resampled preview of the ~670-dpi raster (matplotlib Agg, nearest): a PNG pixel may take the
    # colour of a grid cell adjacent to the one under its centre (<= 1 cell = 0.04 mm). Same test allowing any of the
    # 3 x 3 grid cells around the sampled grid point (added 2026-12-08 with the lossless-raster rework):
    ii, jj = np.nonzero(ok)
    best = np.full(ii.size, np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            zz = Zi[np.clip(ii + di, 0, Zi.shape[0] - 1), np.clip(jj + dj, 0, Zi.shape[1] - 1)]
            best = np.fmin(best, np.abs(dec - zz))
    res["as_rendered"]["frac_within_2_lut_steps_any_adjacent_cell"] = float(np.mean(best <= 2 * step))
    return res


def raster_decode(raster_png, Zi, clim, lut):
    """The lossless raster embedded in the PDF (work/rasters): one pixel per grid cell, row 1 = top. Its colours
    must be exactly the colour-table entries of the MATLAB grid values (index floor((v - c0) / (c1 - c0) * n))."""
    im = np.asarray(Image.open(raster_png).convert("RGB"), int)[::-1]          # back to grid orientation (row 1 = bottom)
    n = lut.shape[0]
    fin = np.isfinite(Zi)
    idx = np.clip(np.floor((Zi[fin] - clim[0]) / (clim[1] - clim[0]) * n), 0, n - 1).astype(int)
    exp = np.round(lut[idx] * 255).astype(int)
    d = np.abs(im[fin] - exp).max(1)
    white = np.all(im[~fin] == 255)
    return {"shape_equals_grid": list(im.shape[:2]) == list(Zi.shape), "n_cells_inside": int(fin.sum()),
            "max_rgb_diff_inside": int(d.max()), "frac_exact_inside": float(np.mean(d == 0)),
            "outside_cells_all_white": bool(white), "raster_md5": md5(raster_png)}


def main():
    t0 = utc()
    pal = palettes()
    LUT = {"seq": pal["SEQ_BLUE"]["lut"], "div": pal["DIV_STOPS"]["lut"]}
    CM = {"seq": pal["SEQ_BLUE"]["cmap"], "div": pal["DIV_STOPS"]["cmap"]}
    z = np.load(IN["topo_npz"], allow_pickle=False)
    times = np.asarray(np.load(IN["times_npz"], allow_pickle=False)["times"], float)
    F1 = loadmat(IN["fig1d_values"])
    F4 = loadmat(IN["fig4c_values"])
    J = {"checks": {}, "palettes": {k: {"stops": v["stops"], "lut_vs_matplotlib_maxdiff": v["lut_vs_matplotlib_maxdiff"]}
                                    for k, v in pal.items()}}
    sel_names = {}
    for s in ("Left-temporal", "Right-temporal", "Left-frontal", "Right-frontal", "Left-occipital",
              "Right-occipital", "Left-parietal", "Right-parietal"):
        sel_names[s] = {n.replace(" ", "") for n in mne.read_vectorview_selection(s)}

    mne_maps = {}
    for t in ("grad", "mag", "eeg"):
        C = {}
        names = strs(z[f"ch__{t}"])
        pos = np.asarray(z[f"pos_mm_mean__{t}"], float)
        ev = evoked(names, pos, t, z[f"evoked_grand_average__{t}"], times)
        it = int(ev.time_as_index(0.100, use_rounding=True)[0])
        C["mne_sample_time_s"] = float(ev.times[it])
        m = F1["vals"][t]
        L = m["layout"]
        c_mm = np.asarray(L["sphere_centre_mm"], float)
        r_mm = float(L["sphere_radius_mm"])
        sphere = np.r_[c_mm / 1000, r_mm / 1000]
        # 1 values (MNE's own picks and merge, default sphere)
        picks, pos_def, merge, ch_names, _, sph_def, _ = _prepare_topomap_plot(ev, t, sphere=None)
        data = ev.data[picks, it]
        if merge:
            data = _merge_ch_data(data, t, [])[0]
            keys = [n[:-1] for n in ch_names]                       # 'MEG011x' -> 'MEG011'
        else:
            keys = list(ch_names)
        mv = data * SCALE[t]
        mlab = strs(m["label"])
        mval = np.asarray(m["values"], float)
        if t == "grad":
            # primary = mean over listeners of MNE's pair merge of each listener's evoked field (same picks)
            pp = np.asarray(z["evoked_per_participant__grad"], float)
            mv_ga = mv
            mv = np.mean([_merge_ch_data(pp[k][picks, it], "grad", [])[0] for k in range(pp.shape[0])], 0) * SCALE[t]
            C["n_listeners_primary"] = int(pp.shape[0])
            mvv_ = F1["vals"]["grad_variant_rms_of_grand_average"]
            vl_ = strs(mvv_["label"])
            vv_ = np.asarray(mvv_["values"], float)[[vl_.index(k) for k in keys]]
            C["variant_rms_of_grand_average_vs_mne_merge_max_rel_diff"] = float(np.max(np.abs(mv_ga - vv_)) / np.max(np.abs(vv_)))
        mpos = np.asarray(m["pos2"], float)
        ix = [mlab.index(k) for k in keys]
        C["n_sensors_mne"] = len(keys)
        C["n_sensors_matlab"] = len(mlab)
        C["values_maxabs_diff"] = float(np.max(np.abs(mv - mval[ix])))
        C["values_max_rel_diff"] = float(np.max(np.abs(mv - mval[ix])) / np.max(np.abs(mval)))
        C["values_identical_to_1e-12_rel"] = bool(C["values_max_rel_diff"] < 1e-12)
        # 2 projection about the MATLAB sphere (bypassing MNE's MEG sphere-z adjustment)
        info = ev.info
        pk = [info["ch_names"].index(n) for n in (names if t != "grad" else [names[p] for p in picks[::2]])]
        p_mne = _auto_topomap_coords(info, pk, ignore_overlap=True, to_sphere=True, sphere=sphere.copy())
        q = (p_mne - sphere[:2])
        p3 = pos[pk] - c_mm
        rad3 = np.linalg.norm(p3, axis=1) / 1000
        az_mne = np.arctan2(q[:, 1], q[:, 0])
        az_ml = np.arctan2(mpos[ix, 1], mpos[ix, 0])
        daz = np.angle(np.exp(1j * (az_mne - az_ml)))
        C["projection_azimuth_maxdiff_rad"] = float(np.max(np.abs(daz)))
        C["projection_radius_maxdiff"] = float(np.max(np.abs(np.linalg.norm(q, axis=1) / rad3 - np.linalg.norm(mpos[ix], axis=1))))
        # 3 orientation
        if t in ("grad", "mag"):
            o = {}
            for s, sn in sel_names.items():
                inn = [i for i, k in enumerate(keys) if (k + ("2" if t == "grad" else "") in sn) or (k + "3" in sn) or (k in sn)]
                xs, ys = mpos[ix][inn, 0], mpos[ix][inn, 1]
                wrong = (xs >= 0) if s.startswith("Left") else (xs <= 0)
                o[s] = {"n": len(inn), "mean_x": float(xs.mean()), "mean_y": float(ys.mean()),
                        "frac_on_expected_side_x": float(1 - wrong.mean()),
                        "other_side": {keys[inn[k]]: float(xs[k]) for k in np.where(wrong)[0]}}
            C["vectorview_selections"] = o
            C["left_right_ok"] = lr_ok(o)
            C["anterior_posterior_ok"] = bool(min(o["Left-frontal"]["mean_y"], o["Right-frontal"]["mean_y"]) >
                                              max(o["Left-occipital"]["mean_y"], o["Right-occipital"]["mean_y"]))
        else:
            sx = np.sign(mpos[ix, 0]) == np.sign(p3[:, 0])
            sy = np.sign(mpos[ix, 1]) == np.sign(p3[:, 1])
            C["eeg_sign_x_matches_head_frame"] = float(np.mean(sx))
            C["eeg_sign_y_matches_head_frame"] = float(np.mean(sy))
            C["left_right_ok"] = bool(sx.all())
            C["anterior_posterior_ok"] = bool(sy.all())
            front = int(np.argmax(pos[pk][:, 1]))
            C["most_anterior_electrode"] = keys[front]
            C["most_anterior_electrode_xy2"] = mpos[ix][front].tolist()
        qd = pos_def - sph_def[:2]
        C["mne_default_layout_corr_x"] = float(np.corrcoef(qd[:, 0], mpos[ix, 0])[0, 1])
        C["mne_default_layout_corr_y"] = float(np.corrcoef(qd[:, 1], mpos[ix, 1])[0, 1])
        big = np.abs(mpos[ix]) > 0.1
        C["mne_default_layout_sign_agreement_x"] = float(np.mean(np.sign(qd[big[:, 0], 0]) == np.sign(mpos[ix][big[:, 0], 0])))
        C["mne_default_layout_sign_agreement_y"] = float(np.mean(np.sign(qd[big[:, 1], 1]) == np.sign(mpos[ix][big[:, 1], 1])))
        C["mne_default_sphere"] = [float(x) for x in sph_def]
        # 4 interpolation on the MATLAB layout
        C.update(interp_check(mpos, mval, m, float(L["R"]), CM["seq" if t == "grad" else "div"]))
        # 5 rendered pixels
        C["pixels"] = pixel_decode(IN["fig1d_png"], np.asarray(m["figure_mm"], float), np.asarray(m["axes_mm"], float),
                                   float(L["R"]), np.asarray(m["xi"], float), np.asarray(m["yi"], float),
                                   np.asarray(m["Zi"], float), np.asarray(m["clim"], float),
                                   LUT["seq" if t == "grad" else "div"], mpos, np.zeros(len(mlab), bool))
        C["raster"] = raster_decode(WORK / "rasters" / f"fig1d_proto__{t}.png", np.asarray(m["Zi"], float),
                                    np.asarray(m["clim"], float), LUT["seq" if t == "grad" else "div"])
        J["checks"][f"fig1d_{t}"] = C
        mne_maps[t] = (ev, it, np.asarray(m["clim"], float), "seq" if t == "grad" else "div")

    # variant map (pair RMS of the grand-average field): pixels
    mvv = F1["vals"]["grad_variant_rms_of_grand_average"]
    Lg = F1["vals"]["grad"]["layout"]
    J["checks"]["fig1d_grad_variant_pixels"] = pixel_decode(
        IN["fig1d_variant_png"], np.asarray(mvv["figure_mm"], float), np.asarray(mvv["axes_mm"], float), float(Lg["R"]),
        np.asarray(mvv["xi"], float), np.asarray(mvv["yi"], float), np.asarray(mvv["Zi"], float),
        np.asarray(mvv["clim"], float), LUT["seq"], np.asarray(mvv["pos2"], float), np.zeros(len(strs(mvv["label"])), bool))
    J["checks"]["fig1d_grad_variant_raster"] = raster_decode(WORK / "rasters" / "fig1d_grad_variant_rms_of_grand_average__grad.png",
                                                             np.asarray(mvv["Zi"], float), np.asarray(mvv["clim"], float), LUT["seq"])
    # independent numpy recomputation of both gradiometer definitions at the sample nearest 100 ms
    names = strs(z["ch__grad"])
    pp = np.asarray(z["evoked_per_participant__grad"], float)
    ga = np.asarray(z["evoked_grand_average__grad"], float)
    it = int(np.argmin(np.abs(times - 0.100)))
    stems = sorted({n[:-1] for n in names})
    rms_pp = np.stack([np.sqrt((pp[:, names.index(s + "2"), it] ** 2 + pp[:, names.index(s + "3"), it] ** 2) / 2) for s in stems], 1).mean(0) * 1e13
    rms_ga = np.array([np.sqrt((ga[names.index(s + "2"), it] ** 2 + ga[names.index(s + "3"), it] ** 2) / 2) for s in stems]) * 1e13
    vlab = strs(mvv["label"])
    plab = strs(F1["vals"]["grad"]["label"])
    J["checks"]["fig1d_grad_primary_mean_of_listener_rms_values_max_rel_diff"] = float(
        np.max(np.abs(rms_pp - np.asarray(F1["vals"]["grad"]["values"], float)[[plab.index(s) for s in stems]])) / np.max(rms_pp))
    J["checks"]["fig1d_grad_variant_rms_of_grand_average_values_max_rel_diff"] = float(
        np.max(np.abs(rms_ga - np.asarray(mvv["values"], float)[[vlab.index(s) for s in stems]])) / np.max(rms_ga))
    J["checks"]["fig1d_grad_primary_n_listeners"] = int(pp.shape[0])

    # ---------------- Fig 4c: searchlight ----------------
    C = {}
    m = F4["vals"]["ssl"]
    L = m["layout"]
    v = np.asarray(z["ssl__grad__A1_H1__mean"], float)
    names = strs(z["ch__grad"])
    pos = np.asarray(z["pos_mm_mean__grad"], float)
    stems = [n[:-1] for n in names if n.endswith("2")]
    i2 = [names.index(s + "2") for s in stems]
    i3 = [names.index(s + "3") for s in stems]
    C["pair_values_identical"] = bool(np.array_equal(v[i2], v[i3]))
    mlab = strs(m["label"])
    ix = [mlab.index(s) for s in stems]
    mval = np.asarray(m["values"], float)
    mpos = np.asarray(m["pos2"], float)
    C["values_maxabs_diff"] = float(np.max(np.abs(v[i2] - mval[ix])))
    sl = json.loads(IN["sl_json"].read_text())["grad/A1/H1"]
    alpha = float(json.loads(IN["cfgA"].read_text())["stats"]["alpha"]["value"])
    hl = np.zeros(len(names), bool)
    sig = [c for c in sl["clusters"] if c["p_fwer"] < alpha]
    for c in sig:
        hl[np.asarray(c["nodes"], int)] = True
    site_hl = hl[i2] | hl[i3]
    C["n_significant_clusters"] = len(sig)
    C["cluster_p_fwer"] = [c["p_fwer"] for c in sig]
    C["n_gradiometers_in_cluster"] = int(hl.sum())
    C["n_sites_marked_json"] = int(site_hl.sum())
    C["highlight_identical_to_matlab"] = bool(np.array_equal(site_hl, np.asarray(m["highlight"], bool)[ix]))
    info = mne.create_info(stems, 200.0, "mag")
    with info._unlock():
        for k, s in enumerate(stems):
            info["chs"][k]["loc"][:3] = pos[i2[k]] / 1000
    c_mm = np.asarray(L["sphere_centre_mm"], float)
    sphere = np.r_[c_mm / 1000, float(L["sphere_radius_mm"]) / 1000]
    p_mne = _auto_topomap_coords(info, list(range(len(stems))), ignore_overlap=True, to_sphere=True, sphere=sphere.copy())
    q = p_mne - sphere[:2]
    rad3 = np.linalg.norm(pos[i2] - c_mm, axis=1) / 1000
    daz = np.angle(np.exp(1j * (np.arctan2(q[:, 1], q[:, 0]) - np.arctan2(mpos[ix, 1], mpos[ix, 0]))))
    C["projection_azimuth_maxdiff_rad"] = float(np.max(np.abs(daz)))
    C["projection_radius_maxdiff"] = float(np.max(np.abs(np.linalg.norm(q, axis=1) / rad3 - np.linalg.norm(mpos[ix], axis=1))))
    o = {}
    for s, sn in sel_names.items():
        inn = [k for k, st in enumerate(stems) if (st + "2") in sn]
        xs, ys = mpos[ix][inn, 0], mpos[ix][inn, 1]
        wrong = (xs >= 0) if s.startswith("Left") else (xs <= 0)
        o[s] = {"n": len(inn), "mean_x": float(xs.mean()), "mean_y": float(ys.mean()),
                "frac_on_expected_side_x": float(1 - wrong.mean()),
                "other_side": {stems[inn[k]]: float(xs[k]) for k in np.where(wrong)[0]}}
    C["vectorview_selections"] = o
    C["left_right_ok"] = lr_ok(o)
    C["anterior_posterior_ok"] = bool(min(o["Left-frontal"]["mean_y"], o["Right-frontal"]["mean_y"]) >
                                      max(o["Left-occipital"]["mean_y"], o["Right-occipital"]["mean_y"]))
    C["marked_sites_by_selection"] = {s: int(sum(site_hl[k] for k, st in enumerate(stems) if (st + "2") in sn)) for s, sn in sel_names.items()}
    # left / midline / right by device x of the site (lead decision MINOR-3: midline = |x| <= 0.1 mm; float32 positions)
    xd = pos[i2][:, 0]
    mid = np.abs(xd) <= 0.1 + 1e-4
    C["marked_sites_device_x_right_midline_left"] = [int(np.sum(site_hl & ~mid & (xd > 0))), int(np.sum(site_hl & mid)),
                                                     int(np.sum(site_hl & ~mid & (xd < 0)))]
    C["marked_midline_sites"] = {stems[k]: float(xd[k]) for k in np.where(site_hl & mid)[0]}
    C["marked_left_sites"] = {stems[k]: float(xd[k]) for k in np.where(site_hl & ~mid & (xd < 0))[0]}
    f4j = json.loads((OUT / "fig4c_proto.json").read_text())["checks"]
    C["split_equals_matlab"] = C["marked_sites_device_x_right_midline_left"] == [f4j["n_sites_right"], f4j["n_sites_midline"], f4j["n_sites_left"]]
    C.update(interp_check(mpos, mval, m, float(L["R"]), CM["div"]))
    C["pixels"] = pixel_decode(IN["fig4c_png"], np.asarray(m["figure_mm"], float), np.asarray(m["axes_mm"], float),
                               float(L["R"]), np.asarray(m["xi"], float), np.asarray(m["yi"], float),
                               np.asarray(m["Zi"], float), np.asarray(m["clim"], float), LUT["div"], mpos,
                               np.asarray(m["highlight"], bool))
    C["raster"] = raster_decode(WORK / "rasters" / "fig4c_proto__ssl.png", np.asarray(m["Zi"], float),
                                np.asarray(m["clim"], float), LUT["div"])
    J["checks"]["fig4c_ssl"] = C

    # ---------------- MNE renderings (MNE default layout, MATLAB colour limits/palettes) ----------------
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, t in zip(axs, ("grad", "mag", "eeg")):
        ev, it, clim, kind = mne_maps[t]
        ev.plot_topomap(times=[ev.times[it]], ch_type=t, axes=ax, colorbar=False, show=False, cmap=CM[kind],
                        vlim=tuple(clim), contours=0, sensors=True)
        ax.set_title(f"{t}: MNE default layout, {1000 * ev.times[it]:.0f} ms", fontsize=7)
    fig.savefig(OUT / "xcheck_mne_fig1d.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(2.8, 2.8))
    mask = np.zeros(len(stems), bool)
    mask[site_hl] = True
    mne.viz.plot_topomap(v[i2], info, axes=ax, show=False, cmap=CM["div"], vlim=tuple(np.asarray(m["clim"], float)),
                         contours=0, sensors=True, mask=mask,
                         mask_params=dict(marker="o", markerfacecolor="none", markeredgecolor="k", markersize=4))
    ax.set_title("MNE default layout, searchlight", fontsize=7)
    fig.savefig(OUT / "xcheck_mne_fig4c.png", dpi=300)
    plt.close(fig)
    # MNE plot_topomap on the FieldTrip layout and outline radius (positions pos2, head circle R; linear)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, t in zip(axs, ("grad", "mag", "eeg")):
        m = F1["vals"][t]
        R_ = float(m["layout"]["R"])
        mne.viz.plot_topomap(np.asarray(m["values"], float), np.asarray(m["pos2"], float), sphere=np.array([0.0, 0.0, 0.0, R_]),
                             axes=ax, show=False, res=301, image_interp="linear", extrapolate="head", border="mean",
                             contours=0, sensors=True, cmap=CM["seq" if t == "grad" else "div"],
                             vlim=tuple(np.asarray(m["clim"], float)))
        ax.set_title(f"{t}: MNE on the FieldTrip layout", fontsize=7)
    fig.savefig(OUT / "xcheck_mne_on_ft_layout_fig1d.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(2.8, 2.8))
    m = F4["vals"]["ssl"]
    R_ = float(m["layout"]["R"])
    mne.viz.plot_topomap(np.asarray(m["values"], float), np.asarray(m["pos2"], float), sphere=np.array([0.0, 0.0, 0.0, R_]),
                         axes=ax, show=False, res=301, image_interp="linear", extrapolate="head", border="mean",
                         contours=0, sensors=True, cmap=CM["div"], vlim=tuple(np.asarray(m["clim"], float)),
                         mask=np.asarray(m["highlight"], bool),
                         mask_params=dict(marker="o", markerfacecolor="none", markeredgecolor="k", markersize=4))
    ax.set_title("MNE on the FieldTrip layout, searchlight", fontsize=7)
    fig.savefig(OUT / "xcheck_mne_on_ft_layout_fig4c.png", dpi=300)
    plt.close(fig)
    compose(OUT / "compare_fig1d.png", [crop(IN["v3_fig1"], V3_CROP["fig1d"]), OUT / "xcheck_mne_fig1d.png",
                                        OUT / "xcheck_mne_on_ft_layout_fig1d.png", IN["fig1d_png"]],
            ["v3 panel (E9, 180 ms; Python/MNE)", "MNE Evoked.plot_topomap, MNE default layout",
             "MNE plot_topomap on the FieldTrip layout", "MATLAB/FieldTrip prototype"])
    compose(OUT / "compare_fig4c.png", [crop(IN["v3_fig4"], V3_CROP["fig4c"]), OUT / "xcheck_mne_fig4c.png",
                                        OUT / "xcheck_mne_on_ft_layout_fig4c.png", IN["fig4c_png"]],
            ["v3 panel (Python/MNE)", "MNE plot_topomap, MNE default layout", "MNE on the FieldTrip layout",
             "MATLAB/FieldTrip prototype"])

    # verdicts
    ch = J["checks"]
    verdict = {}

    def px_ok(p):
        return (p["as_rendered"]["frac_within_2_lut_steps_any_adjacent_cell"] > 0.95
                and p["as_rendered"]["pearson_r"] > p["flipped_up_down"]["pearson_r"]
                and p["as_rendered"]["pearson_r"] > p["flipped_left_right"]["pearson_r"])

    def raster_ok(r):
        return r["shape_equals_grid"] and r["max_rgb_diff_inside"] == 0 and r["outside_cells_all_white"]
    for t in ("grad", "mag", "eeg"):
        c = ch[f"fig1d_{t}"]
        verdict[f"fig1d_{t}"] = bool(c["values_identical_to_1e-12_rel"] and c["projection_azimuth_maxdiff_rad"] < 1e-9
                                     and c.get("variant_rms_of_grand_average_vs_mne_merge_max_rel_diff", 0) < 1e-12
                                     and c["projection_radius_maxdiff"] < 1e-9 and c["left_right_ok"] and c["anterior_posterior_ok"]
                                     and raster_ok(c["raster"]) and px_ok(c["pixels"]))
    verdict["fig1d_grad_variant"] = bool(raster_ok(ch["fig1d_grad_variant_raster"]) and px_ok(ch["fig1d_grad_variant_pixels"])
                                         and ch["fig1d_grad_variant_rms_of_grand_average_values_max_rel_diff"] < 1e-12
                                         and ch["fig1d_grad_primary_mean_of_listener_rms_values_max_rel_diff"] < 1e-12)
    c = ch["fig4c_ssl"]
    verdict["fig4c"] = bool(c["values_maxabs_diff"] == 0 and c["highlight_identical_to_matlab"] and c["split_equals_matlab"]
                            and c["left_right_ok"] and c["anterior_posterior_ok"]
                            and c["projection_azimuth_maxdiff_rad"] < 1e-9 and c["projection_radius_maxdiff"] < 1e-9
                            and raster_ok(c["raster"]) and px_ok(c["pixels"]))
    J["verdict"] = verdict
    t1 = utc()
    code = Path(__file__).resolve()
    outs = [OUT / n for n in ("xcheck_mne_fig1d.png", "xcheck_mne_fig4c.png", "xcheck_mne_on_ft_layout_fig1d.png",
                              "xcheck_mne_on_ft_layout_fig4c.png", "compare_fig1d.png", "compare_fig4c.png")]
    J["provenance"] = {"script": str(code), "script_md5": md5(code), "start_utc": t0, "end_utc": t1,
                       "host": platform.node(), "python": sys.version.split()[0], "mne": mne.__version__, "workers": 1,
                       "inputs": {k: str(p) for k, p in IN.items()}, "inputs_md5": {k: md5(p) for k, p in IN.items()},
                       "outputs": [str(p) for p in outs], "outputs_md5": {p.name: md5(p) for p in outs},
                       "code_md5": {p.name: md5(p) for p in sorted(CODE.glob("*.m")) + sorted(CODE.glob("*.py"))}}
    (OUT / "xcheck_topo_mne.json").write_text(json.dumps(J, indent=1, default=float))
    print(json.dumps({"verdict": verdict, "checks": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)}
                                                    if isinstance(v, dict) else v for k, v in ch.items()}}, indent=1, default=float))


def lr_ok(o):
    """Left/right: every sensor of the temporal selections on its side; every selection's mean on its side;
    sensors of the other selections found on the other side lie at the midline (|x| < 0.1 of the equator radius;
    the MNE Vectorview frontal/occipital selections include midline sensors)."""
    temporal = all(o[s]["frac_on_expected_side_x"] == 1.0 for s in ("Left-temporal", "Right-temporal"))
    means = all((v["mean_x"] < 0) == s.startswith("Left") for s, v in o.items())
    midline = all(abs(x) < 0.1 for v in o.values() for x in v["other_side"].values())
    return bool(temporal and means and midline)


def interp_check(mpos, mval, m, R, cmap):
    """MNE pseudo-points and MNE 'linear' interpolation on the MATLAB layout vs the MATLAB port and grid."""
    out = {}
    new_pos, _, tri = _get_extra_points(mpos.copy(), "head", (0.0, 0.0), (R, R))
    ex = np.c_[np.asarray(m["extra_x"], float), np.asarray(m["extra_y"], float)]
    out["extra_points_n_mne"] = int(new_pos.shape[0])
    out["extra_points_n_matlab"] = int(ex.shape[0])
    if new_pos.shape == ex.shape:
        out["extra_points_pos_maxdiff"] = float(np.max(np.abs(new_pos - ex)))
        gd = _GridData(mpos.copy(), "linear", "head", (0.0, 0.0), (R, R), "mean")
        gd.set_values(mval)
        ve = gd.interpolator.values.ravel()[mpos.shape[0]:]
        out["extra_points_value_maxdiff_rel"] = float(np.max(np.abs(ve - np.asarray(m["extra_v"], float))) / np.max(np.abs(mval)))
    fig, ax = plt.subplots(figsize=(2, 2))
    im, _ = mne.viz.plot_topomap(mval, mpos, sphere=np.array([0.0, 0.0, 0.0, R]), axes=ax, show=False, res=301,
                                 image_interp="linear", extrapolate="head", border="mean", contours=0, cmap=cmap,
                                 outlines="head")
    Zm = np.asarray(np.ma.filled(im.get_array(), np.nan), float)
    ext = im.get_extent()
    plt.close(fig)
    xg = np.linspace(ext[0], ext[1], Zm.shape[1])
    yg = np.linspace(ext[2], ext[3], Zm.shape[0])
    XX, YY = np.meshgrid(xg, yg)
    hull = Delaunay(mpos)
    inside = hull.find_simplex(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape) >= 0
    Zi = np.asarray(m["Zi"], float)
    f = RegularGridInterpolator((np.asarray(m["yi"], float), np.asarray(m["xi"], float)), Zi, bounds_error=False, fill_value=np.nan)
    Zml = f(np.c_[YY.ravel(), XX.ravel()]).reshape(XX.shape)
    ok = inside & np.isfinite(Zm) & np.isfinite(Zml)
    rng = float(np.ptp(mval))
    out["mne_vs_matlab_grid_n_points_in_hull"] = int(ok.sum())
    out["mne_vs_matlab_grid_pearson_r"] = float(np.corrcoef(Zm[ok], Zml[ok])[0, 1])
    out["mne_vs_matlab_grid_median_absdiff_rel_range"] = float(np.median(np.abs(Zm[ok] - Zml[ok])) / rng)
    out["mne_vs_matlab_grid_p99_absdiff_rel_range"] = float(np.percentile(np.abs(Zm[ok] - Zml[ok]), 99) / rng)
    out["matlab_grid_range"] = [float(np.nanmin(Zi)), float(np.nanmax(Zi))]
    out["data_range"] = [float(mval.min()), float(mval.max())]
    return out


def crop(p, box):
    tmp = WORK / f"_crop_{Path(p).stem}.png"
    Image.open(p).convert("RGB").crop(box).save(tmp)
    return tmp


def compose(dst, paths, titles, h=700):
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        ims.append(im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS))
    W = sum(i.width for i in ims) + 40 * (len(ims) + 1)
    canvas = Image.new("RGB", (W, h + 90), "white")
    x = 40
    fig = plt.figure(figsize=(W / 100, 0.6), dpi=100)
    for im, t in zip(ims, titles):
        canvas.paste(im, (x, 80))
        fig.text((x + im.width / 2) / W, 0.4, t, ha="center", va="center", fontsize=16)
        x += im.width + 40
    tmp = WORK / "_titles.png"
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    canvas.paste(Image.open(tmp).convert("RGB").resize((W, 60)), (0, 10))
    canvas.save(dst)
    for p in paths:
        if Path(p).name.startswith("_crop_"):
            Path(p).unlink()
    tmp.unlink()


if __name__ == "__main__":
    main()
