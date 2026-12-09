#!/usr/bin/env python3
"""xcheck_cortex.py -- matlab_v4 figure prototypes, cross-check (b) of the MATLAB cortex renderings (Fig 2e)
(EXEC-FIG, 2026-12-08).

Independent of the MATLAB code path: the stored v3 maps and thresholds are read directly from
sim/results/fig2d_maps_<mod>.{json,npz} and thresholds_<mod>.json; the fsaverage geometry is read with nibabel and
MNE. Compared with what MATLAB put on the rendered patch objects (work/fig2e_rendered_<mod>.mat, read back from
the patch: interpolated values, colour rule, per-vertex colours) and with the rendered PNGs.

Checks (written to out/xcheck_cortex.json):
 1 values      the values MATLAB was given for each tile (vals_ico_in) and the values on the rendered patch at the
               2,562 ico4 vertices of the hemisphere equal ratio = selected map / threshold computed here (exact).
 2 interpolation  an independent barycentric interpolation (ico4 triangles of the MNE source space on ?h.sphere,
               KD-tree search, numpy solve) reproduces the rendered values at all 163,842 vertices.
 3 colours     the per-vertex colours on the rendered patch equal the colour rule (2026-12-08 rework): ratio > 0 ->
               LUT[floor(ratio / vmax * 256)], unshaded; otherwise the binary sulcal grey (sulc > 0) x
               min(1, 0.45 + 0.60 |n . view|) with n = area-weighted vertex normal computed here; LUT rebuilt from the
               figlib stops; vmax = max ratio over the MEG and EEG panels together (common scale).
 3b truth display  the display-only truth clean-up (single-vertex holes filled, pieces of <= 3 vertices omitted,
               ico4 mesh) recomputed here with scipy equals the indicator MATLAB contoured (tdisp), and the counts
               recorded in fig2e_proto_<mod>.json.
 4 vertex order MNE source-space vertices (vertno) equal fsaverage white-surface vertices 0..2561 in both
               hemispheres; the truth vertices of each cell are in the left hemisphere; their aparc labels and
               connected components (ico4 mesh) are listed.
 5 orientation the silhouette of each tile in the rendered PNG matches the projected fsaverage surface for its view
               (camera on -x for left lateral / right medial: anterior to the left; on +x otherwise; z up), and
               fits worse when flipped up-down or left-right (guards against a flipped raster).
Also writes out/compare_fig2e_meg.png (v3 Fig 2 panel | MATLAB prototype).

Run: cd $M/code && OMP_NUM_THREADS=2 nice -n 10 $R/venv/bin/python -I xcheck_cortex.py
"""
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402

ROOT = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = ROOT / "revision_20261204_v3"
MV4 = V / "figures" / "matlab_v4"
WORK, OUT, CODE = MV4 / "work", MV4 / "out", MV4 / "code"
SIMRES = V / "sim" / "results"
SURF = ROOT / "subjects" / "fsaverage" / "surf"
CELLS = ["HG_15|uniform|E2", "HG_15|pure_pattern|E2", "STG_15|uniform|E2", "STG_15|pure_pattern|E2"]
METHODS = ["U1", "M1", "M2", "M2d"]
IN = {
    "sim_config": V / "sim" / "code" / "sim_config.json",
    "src": ROOT / "analysis" / "corrected_MEG_anatomical_geometry_v1" / "fsaverage-ico4-src.fif",
    "figlib": V / "figures" / "code" / "figlib.py",
    "aparc_lh": ROOT / "subjects" / "fsaverage" / "label" / "lh.aparc.annot",
    "v3_fig2": V / "figures" / "out" / "Fig2.png",
}
for mod in ("meg", "eeg"):
    IN[f"maps_{mod}_json"] = SIMRES / f"fig2d_maps_{mod}.json"
    IN[f"maps_{mod}_npz"] = SIMRES / f"fig2d_maps_{mod}.npz"
    IN[f"thr_{mod}"] = SIMRES / f"thresholds_{mod}.json"
    IN[f"rendered_{mod}"] = WORK / f"fig2e_rendered_{mod}.mat"
    IN[f"proto_{mod}_json"] = OUT / f"fig2e_proto_{mod}.json"
for h in ("lh", "rh"):
    for s in ("sphere", "inflated", "pial", "white", "sulc"):
        IN[f"{h}_{s}"] = SURF / f"{h}.{s}"
PNG = {n: OUT / f"{n}.png" for n in ("fig2e_proto_meg", "fig2e_proto_eeg", "fig2e_proto_meg_both_hemispheres",
                                     "fig2e_proto_meg_pial_variant")}
V3_CROP = (900, 1150, 2125, 2043)  # display crop of the v3 Fig 2 brain panel for the composite only


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def lut_from_figlib(name="SEQ_BLUE", n=256):
    a = re.findall(r"#[0-9a-fA-F]{6}", re.search(name + r"\s*=\s*\[(.*?)\]", IN["figlib"].read_text()).group(1))
    rgb = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in a])
    x = np.linspace(0, 1, len(a))
    xi = np.linspace(0, 1, n)
    return np.stack([np.interp(xi, x, rgb[:, k]) for k in range(3)], 1)


def h5read(f, obj):
    if isinstance(obj, h5py.Dataset):
        cls = obj.attrs.get("MATLAB_class", b"").decode()
        a = obj[()]
        if cls == "char":
            return "".join(chr(c) for c in a.ravel(order="F"))
        if cls == "logical":
            return a.T.astype(bool)
        return np.asarray(a).T
    raise TypeError(type(obj))


def read_rec(p):
    with h5py.File(p, "r") as f:
        g = f["rec"]
        fields = list(g.keys())
        n = g[fields[0]].size
        recs = []
        for i in range(n):
            r = {}
            for k in fields:
                ref = g[k][()].ravel(order="F")[i]
                try:
                    r[k] = h5read(f, f[ref])
                except TypeError:                     # nested structs (shade, outline_counts): not needed here
                    pass
            recs.append(r)
        top = {k: h5read(f, f[k]) for k in ("lut", "sulcus", "gyrus", "clim_", "tdisp")}
    for r in recs:
        for k in ("values_hi", "vals_ico_in", "show", "axes_mm"):
            r[k] = np.asarray(r[k]).ravel()
    return recs, top


def interp_matrix(sph, use_tris, nico):
    """Independent barycentric interpolation from ico4 vertices (0..nico-1) to every vertex on the sphere:
    candidate triangles = those incident to the 1st, 2nd, 3rd nearest ico4 vertex (KD-tree on unit vectors);
    weights = solution of p = a A + b B + c C (numpy), normalised to sum 1 (gnomonic barycentrics); the
    candidate with the largest minimum weight (>= -1e-9) is used; fallback = all triangles."""
    U = sph / np.linalg.norm(sph, axis=1, keepdims=True)
    N = U.shape[0]
    Uc = U[:nico]
    nt = len(use_tris)
    cnt = np.zeros(nico, int)
    kmax = int(np.bincount(np.asarray(use_tris).ravel(), minlength=nico).max())
    inc = -np.ones((nico, kmax), int)
    for t, tri in enumerate(use_tris):
        for v in tri:
            inc[v, cnt[v]] = t
            cnt[v] += 1
    A = np.transpose(Uc[use_tris], (0, 2, 1))  # (nt, 3, 3): columns = triangle vertices
    q = np.arange(nico, N)
    _, near = cKDTree(Uc).query(U[q], k=3)
    T = -np.ones(N, int)
    Wt = np.zeros((N, 3))
    todo = np.ones(q.size, bool)
    for kk in range(3):
        idx = np.where(todo)[0]
        cand = inc[near[idx, kk]]                                     # (n, kmax)
        valid = cand >= 0
        cs = np.where(valid, cand, 0)
        rhs = np.broadcast_to(U[q[idx]][:, None, :, None], (idx.size, kmax, 3, 1))
        w = np.linalg.solve(A[cs], rhs)[..., 0]
        sw = w.sum(-1, keepdims=True)
        valid &= sw[..., 0] > 0                                       # the ray hits the triangle in front
        w = w / np.where(sw > 0, sw, 1.0)
        m = np.where(valid, w.min(-1), -np.inf)
        b = np.argmax(m, 1)
        ok = m[np.arange(idx.size), b] >= -1e-9
        sel = idx[ok]
        T[q[sel]] = cs[ok, b[ok]]
        Wt[q[sel]] = w[ok, b[ok]]
        todo[sel] = False
    n_fallback = int(todo.sum())
    for j in np.where(todo)[0]:
        w = np.linalg.solve(A, np.repeat(U[q[j]][None, :, None], nt, 0))[..., 0]
        sw = w.sum(1, keepdims=True)
        w = w / np.where(sw > 0, sw, 1.0)
        b = int(np.argmax(np.where(sw[:, 0] > 0, w.min(1), -np.inf)))
        T[q[j]] = b
        Wt[q[j]] = w[b]
    Wt[q] = np.clip(Wt[q], 0, None)
    Wt[q] = Wt[q] / Wt[q].sum(1, keepdims=True)
    rows = np.r_[np.arange(nico), np.repeat(q, 3)]
    cols = np.r_[np.arange(nico), use_tris[T[q]].ravel()]
    vals = np.r_[np.ones(nico), Wt[q].ravel()]
    return csr_matrix((vals, (rows, cols)), shape=(N, nico)), n_fallback


def silhouette(rr, tri, hemi, view, width=600):
    lateral_left = (hemi == "lh") == (view == "lateral")
    xy = np.c_[-rr[:, 1], rr[:, 2]] if lateral_left else np.c_[rr[:, 1], rr[:, 2]]
    lo, hi = xy.min(0), xy.max(0)
    s = (width - 1) / (hi[0] - lo[0])
    H = int(np.ceil((hi[1] - lo[1]) * s)) + 1
    P = np.c_[(xy[:, 0] - lo[0]) * s, (hi[1] - xy[:, 1]) * s]  # image rows from the top (z up)
    im = Image.new("L", (width, H), 0)
    d = ImageDraw.Draw(im)
    for t in tri:
        d.polygon([tuple(P[t[0]]), tuple(P[t[1]]), tuple(P[t[2]])], fill=255)
    return np.asarray(im) > 0


def bbox_norm(mask, shape):
    r = np.where(mask.any(1))[0]
    c = np.where(mask.any(0))[0]
    m = mask[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((shape[1], shape[0]), Image.NEAREST)) > 127


def iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def vertex_normals(rr, tri):
    fn = np.cross(rr[tri[:, 1]] - rr[tri[:, 0]], rr[tri[:, 2]] - rr[tri[:, 0]])
    N = np.zeros_like(rr)
    for j in range(3):
        np.add.at(N, tri[:, j], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), np.finfo(float).eps)
    if np.mean(np.sum(N * (rr - rr.mean(0)), 1)) < 0:
        N = -N
    return N


def truth_display(t, use_tris):
    """Display clean-up recomputed here: fill single-vertex holes, then drop pieces of <= 3 vertices."""
    n = t.size
    e = np.vstack([use_tris[:, [0, 1]], use_tris[:, [1, 2]], use_tris[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    t = t.copy()
    out = {"n_truth": int(t.sum())}
    idx = np.flatnonzero(~t)
    if t.any() and idx.size:
        nc, lab = connected_components(A[idx][:, idx], directed=False)
        sz = np.bincount(lab)
        bg = int(np.argmax(sz))
        single = np.array([(sz[l] == 1 and l != bg) for l in lab])
        t[idx[single]] = True
        out["n_single_vertex_holes_filled"] = int(single.sum())
    else:
        out["n_single_vertex_holes_filled"] = 0
    idx = np.flatnonzero(t)
    if idx.size:
        nc, lab = connected_components(A[idx][:, idx], directed=False)
        sz = np.bincount(lab)
        drop = sz[lab] <= 3
        t[idx[drop]] = False
        out["n_pieces_omitted"] = int(np.sum(sz <= 3))
        out["n_vertices_omitted"] = int(drop.sum())
    else:
        out["n_pieces_omitted"] = 0
        out["n_vertices_omitted"] = 0
    out["n_truth_displayed"] = int(t.sum())
    return t, out


def main():
    t0 = utc()
    J = {"checks": {}}
    sc = json.loads(IN["sim_config"].read_text())
    rtag = f"{sc['methods']['searchlight_radius_mm']:g}"
    src = mne.read_source_spaces(IN["src"], verbose=False)
    geo = {}
    for h, s in zip(("lh", "rh"), src):
        sph, ftri = nib.freesurfer.read_geometry(str(IN[f"{h}_sphere"]))
        white, _ = nib.freesurfer.read_geometry(str(IN[f"{h}_white"]))
        infl, _ = nib.freesurfer.read_geometry(str(IN[f"{h}_inflated"]))
        pial, _ = nib.freesurfer.read_geometry(str(IN[f"{h}_pial"]))
        sulc = nib.freesurfer.read_morph_data(str(IN[f"{h}_sulc"]))
        vno = np.asarray(s["vertno"])
        assert np.array_equal(vno, np.arange(vno.size))
        nico = vno.size
        t1 = time.time()
        W, nfb = interp_matrix(sph, np.asarray(s["use_tris"]), nico)
        geo[h] = {"W": W, "sulc": sulc, "inflated": infl, "pial": pial, "tri": ftri, "nico": nico,
                  "use_tris": np.asarray(s["use_tris"])}
        J["checks"][f"{h}_geometry"] = {
            "n_vertices_full": int(sph.shape[0]), "n_ico": int(nico), "vertno_is_0_to_nico_minus_1": True,
            "src_rr_vs_white_maxdiff_mm": float(np.max(np.abs(s["rr"][vno] * 1000 - white[:nico]))),
            "src_np_equals_full_vertex_count": bool(s["np"] == sph.shape[0]),
            "interp_n_fallback": int(nfb), "interp_row_sum_maxdev": float(np.max(np.abs(np.asarray(W.sum(1)).ravel() - 1))),
            "interp_seconds": round(time.time() - t1, 1)}
    lut = lut_from_figlib()
    annot, ctab, names = nib.freesurfer.read_annot(str(IN["aparc_lh"]))
    names = [n.decode() for n in names]
    sil_cache = {}
    nrm_cache = {}
    # common colour scale (lead decision MINOR-7): vmax = max ratio over the MEG and EEG panels
    panel_max = {}
    for mod in ("meg", "eeg"):
        mj_ = json.loads(IN[f"maps_{mod}_json"].read_text())
        mz_ = np.load(IN[f"maps_{mod}_npz"], allow_pickle=False)
        thr_ = json.loads(IN[f"thr_{mod}"].read_text())["thresholds"]
        panel_max[mod] = max(float(np.max(np.asarray(mz_[f"{c}|selected|{m}"], float) / float(thr_[f"{mj_['kernel']}|{m}|{rtag}"])))
                             for c in CELLS for m in METHODS)
    vmax_common = max(panel_max.values())
    J["checks"]["panel_max"] = panel_max
    J["checks"]["vmax_common"] = vmax_common
    for mod in ("meg", "eeg"):
        C = {}
        mj = json.loads(IN[f"maps_{mod}_json"].read_text())
        assert md5(IN[f"maps_{mod}_npz"]) == mj["npz_md5"]
        mz = np.load(IN[f"maps_{mod}_npz"], allow_pickle=False)
        thr_all = json.loads(IN[f"thr_{mod}"].read_text())["thresholds"]
        ratio = {}
        for c in CELLS:
            for m in METHODS:
                tj = float(mj["cells"][c]["thresholds"][m])
                tt = float(thr_all[f"{mj['kernel']}|{m}|{rtag}"])
                assert tj == tt, (mod, c, m, tj, tt)
                ratio[(c, m)] = np.asarray(mz[f"{c}|selected|{m}"], float) / tt
        vmax = vmax_common
        recs, top = read_rec(IN[f"rendered_{mod}"])
        pj = json.loads(IN[f"proto_{mod}_json"].read_text())
        png_cache = {}
        C["n_tiles"] = len(recs)
        C["vmax_python"] = vmax
        C["clim_matlab"] = np.asarray(top["clim_"], float).ravel().tolist()
        C["vmax_equal"] = bool(vmax == C["clim_matlab"][1])
        C["lut_vs_figlib_maxdiff"] = float(np.max(np.abs(np.asarray(top["lut"], float) - lut)))
        gy, su = np.asarray(top["gyrus"], float).ravel(), np.asarray(top["sulcus"], float).ravel()
        worst = {"vals_ico_in": 0.0, "values_hi_at_ico": 0.0, "values_hi_all_vs_python_interp": 0.0,
                 "show_rule_mismatch": 0, "rgb_vertex_maxdiff": 0.0}
        tiles = []
        for r in recs:
            h = r["hemi"]
            g = geo[h]
            off = 0 if h == "lh" else geo["lh"]["nico"]
            rv = ratio[(r["cell"], r["method"])][off:off + g["nico"]]
            d1 = float(np.max(np.abs(r["vals_ico_in"] - rv)))
            d2 = float(np.max(np.abs(r["values_hi"][:g["nico"]] - rv)))
            vh = g["W"] @ rv
            d3 = float(np.max(np.abs(r["values_hi"] - vh)))
            show = r["values_hi"] > 0
            mis = int(np.sum(show != r["show"]))
            idx = np.clip(np.floor(r["values_hi"] / vmax * lut.shape[0]), 0, lut.shape[0] - 1).astype(int)
            sul = g["sulc"] > 0
            nk = (h, r["surf"])
            if nk not in nrm_cache:
                nrm_cache[nk] = np.abs(vertex_normals(g[r["surf"]], g["tri"])[:, 0])   # |n . view|, view = +-x
            sg = np.minimum(1.0, 0.45 + 0.60 * nrm_cache[nk])
            exp = np.where(sul[:, None], su[None, :], gy[None, :]) * sg[:, None]
            col = lut[idx]
            exp[show] = col[show]
            d4 = float(np.max(np.abs(np.asarray(r["rgb_vertex"], float) - exp)))
            worst["vals_ico_in"] = max(worst["vals_ico_in"], d1)
            worst["values_hi_at_ico"] = max(worst["values_hi_at_ico"], d2)
            worst["values_hi_all_vs_python_interp"] = max(worst["values_hi_all_vs_python_interp"], d3)
            worst["show_rule_mismatch"] += mis
            worst["rgb_vertex_maxdiff"] = max(worst["rgb_vertex_maxdiff"], d4)
            worst["rgb_vertex_maxdiff_coloured"] = max(worst.get("rgb_vertex_maxdiff_coloured", 0.0),
                                                       float(np.max(np.abs(np.asarray(r["rgb_vertex"], float)[show] - lut[idx][show]))) if show.any() else 0.0)
            # 5 orientation: silhouette of the tile in the PNG
            key = (h, r["view"], r["surf"])
            if key not in sil_cache:
                sil_cache[key] = silhouette(g[r["surf"]], g["tri"], h, r["view"])
            exp_m = sil_cache[key]
            fm = np.asarray(pj["figure_mm"][r["figure"]], float)
            if r["figure"] not in png_cache:
                png_cache[r["figure"]] = np.asarray(Image.open(PNG[r["figure"]]).convert("RGB"), float) / 255
            im = png_cache[r["figure"]]
            ppm = im.shape[1] / fm[0]
            x, y, w, hh = r["axes_mm"]
            tile = im[int(round(y * ppm)):int(round((y + hh) * ppm)), int(round(x * ppm)):int(round((x + w) * ppm))]
            got = ndimage.binary_fill_holes(np.any(tile < 0.985, axis=2))
            lab, nl = ndimage.label(got)
            if nl > 1:
                got = lab == (1 + int(np.argmax(ndimage.sum(got, lab, range(1, nl + 1)))))
            G = bbox_norm(got, exp_m.shape)
            tiles.append({"figure": r["figure"], "cell": r["cell"], "method": r["method"], "hemi": h, "view": r["view"],
                          "surf": r["surf"], "iou": iou(G, exp_m), "iou_flip_ud": iou(G, exp_m[::-1]),
                          "iou_flip_lr": iou(G, exp_m[:, ::-1]),
                          "aspect_png": float(got.any(0).sum() / got.any(1).sum()),
                          "aspect_expected": float(exp_m.shape[1] / exp_m.shape[0])})
        C["max_abs_diff"] = worst
        C["values_exact"] = bool(worst["vals_ico_in"] == 0 and worst["values_hi_at_ico"] == 0)
        C["interp_matches_python"] = bool(worst["values_hi_all_vs_python_interp"] < 1e-12)
        C["colours_match_rule"] = bool(worst["show_rule_mismatch"] == 0 and worst["rgb_vertex_maxdiff"] < 1e-9
                                       and worst["rgb_vertex_maxdiff_coloured"] < 1e-12)
        C["tiles"] = tiles
        C["orientation_min_iou"] = min(t["iou"] for t in tiles)
        C["orientation_max_flip_iou"] = max(max(t["iou_flip_ud"], t["iou_flip_lr"]) for t in tiles)
        C["orientation_ok"] = bool(all(t["iou"] >= 0.95 and t["iou"] - max(t["iou_flip_ud"], t["iou_flip_lr"]) >= 0.05 for t in tiles))
        # 4 truth vertices
        T = {}
        A = coo_matrix((np.ones(geo["lh"]["use_tris"].size),
                        (geo["lh"]["use_tris"].ravel(), np.roll(geo["lh"]["use_tris"], 1, axis=1).ravel())),
                       shape=(geo["lh"]["nico"],) * 2).tocsr()
        A = A + A.T
        for c in CELLS:
            tr = np.asarray(mz[f"{c}|truth"], bool)
            tl = np.where(tr[:geo["lh"]["nico"]])[0]
            ncomp, lab = connected_components(A[tl][:, tl], directed=False)
            lbl = [names[a] if a >= 0 else "unknown" for a in annot[tl]]
            u, cn = np.unique(lbl, return_counts=True)
            T[c] = {"n_lh": int(tl.size), "n_rh": int(tr[geo["lh"]["nico"]:].sum()),
                    "aparc_counts": dict(sorted(zip(u.tolist(), cn.tolist()), key=lambda z: -z[1])),
                    "n_components_ico4": int(ncomp), "component_sizes": sorted(np.bincount(lab).tolist(), reverse=True)}
        C["truth"] = T
        # 3b display truth
        tdisp = np.asarray(top["tdisp"]).astype(bool)          # cells x 5124 (MATLAB orientation restored by .T)
        TD = {}
        ok_all = True
        for i, c in enumerate(CELLS):
            tr = np.asarray(mz[f"{c}|truth"], bool)
            for hi, h in enumerate(("lh", "rh")):
                o_ = geo["lh"]["nico"] * hi
                mine, cnt = truth_display(tr[o_:o_ + geo[h]["nico"]], geo[h]["use_tris"])
                same = bool(np.array_equal(mine, tdisp[i, o_:o_ + geo[h]["nico"]]))
                js = pj["truth_display"][c.replace("|", "_")][h]
                cnt_same = all(int(js[k]) == cnt[k] for k in ("n_truth", "n_single_vertex_holes_filled", "n_pieces_omitted",
                                                              "n_vertices_omitted", "n_truth_displayed"))
                ok_all &= same and cnt_same
                TD[f"{c}|{h}"] = dict(cnt, indicator_equals_matlab=same, counts_equal_json=cnt_same)
        C["truth_display"] = TD
        C["truth_display_ok"] = bool(ok_all)
        J["checks"][mod] = C
    # truth arrays MEG vs EEG
    zm = np.load(IN["maps_meg_npz"], allow_pickle=False)
    ze = np.load(IN["maps_eeg_npz"], allow_pickle=False)
    J["checks"]["truth_meg_equals_eeg"] = {c: bool(np.array_equal(zm[f"{c}|truth"], ze[f"{c}|truth"])) for c in CELLS}
    # composite
    crop = WORK / "_crop_fig2.png"
    Image.open(IN["v3_fig2"]).convert("RGB").crop(V3_CROP).save(crop)
    compose(OUT / "compare_fig2e_meg.png", [crop, PNG["fig2e_proto_meg"]],
            ["v3 Fig 2 panel (Python, flat-shaded ico4)", "MATLAB prototype (full-resolution fsaverage; data unshaded)"])
    crop.unlink()
    J["verdict"] = {m: bool(J["checks"][m]["values_exact"] and J["checks"][m]["interp_matches_python"]
                            and J["checks"][m]["colours_match_rule"] and J["checks"][m]["vmax_equal"]
                            and J["checks"][m]["orientation_ok"] and J["checks"][m]["truth_display_ok"]) for m in ("meg", "eeg")}
    t1 = utc()
    code = Path(__file__).resolve()
    ins = dict(IN, **{f"png_{k}": v for k, v in PNG.items()})
    outs = [OUT / "compare_fig2e_meg.png"]
    J["provenance"] = {"script": str(code), "script_md5": md5(code), "start_utc": t0, "end_utc": t1,
                       "host": platform.node(), "python": sys.version.split()[0], "mne": mne.__version__,
                       "nibabel": nib.__version__, "workers": 1,
                       "inputs": {k: str(p) for k, p in ins.items()}, "inputs_md5": {k: md5(p) for k, p in ins.items()},
                       "outputs": [str(p) for p in outs], "outputs_md5": {p.name: md5(p) for p in outs},
                       "code_md5": {p.name: md5(p) for p in sorted(CODE.glob("*.m")) + sorted(CODE.glob("*.py"))}}
    (OUT / "xcheck_cortex.json").write_text(json.dumps(J, indent=1, default=float))
    summary = {m: {k: v for k, v in J["checks"][m].items() if k not in ("tiles", "truth")} for m in ("meg", "eeg")}
    print(json.dumps({"verdict": J["verdict"], "summary": summary,
                      "geometry": {h: J["checks"][f"{h}_geometry"] for h in ("lh", "rh")},
                      "truth_meg_equals_eeg": J["checks"]["truth_meg_equals_eeg"]}, indent=1, default=float))


def compose(dst, paths, titles, h=900):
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
    tmp = WORK / "_titles2.png"
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    canvas.paste(Image.open(tmp).convert("RGB").resize((W, 60)), (0, 10))
    canvas.save(dst)
    tmp.unlink()


if __name__ == "__main__":
    main()
