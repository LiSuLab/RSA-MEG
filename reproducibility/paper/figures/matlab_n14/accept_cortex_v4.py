#!/usr/bin/env python3
"""accept_cortex_v4.py (EXEC-FIG, stage 1): acceptance checks 3 and 4 of MAP_SPEC_V4 r4 section 1.8 for the cortex
packages Fig2e, FigS8, Fig3a, FigS2, FigS7, FigS9, independent of the MATLAB code path.

Per tile (values.json 'tiles' record + its raster in the package):
  values      the tile's ico4 map recomputed here from the source files (npz/json; cluster node sets from the Python
              export work/v4/fig*_inputs.mat), interpolated to the 163,842 vertices with an independent barycentric
              interpolation (xcheck_cortex.interp_matrix, KD-tree + numpy solve on ?h.sphere).
  silhouette  the non-white pixels of the raster vs the projected inflated surface (PIL triangle fill on the tile's
              recorded view window): IoU >= 0.98, and the IoU after an up-down or anterior-posterior flip is lower.
  readback    colour at the pixel of every visible vertex inside a uniform region (vertex and its 1-ring share the
              coloured / grey state; z-buffer of the projected vertices, 3 x 3 minimum, 1 mm tolerance): coloured
              vertices -> nearest lookup-table entry -> value; error / ref, ref = vmax (sequential) or half-range
              (diverging); gate median <= 5 %; p90 and the share > 10 % reported; vertices beyond the limits
              excluded and counted. Grey vertices: channel difference to the shaded sulcal grey reported.
  count       coloured ico4 vertices (values.json n_ico4_coloured) = the count of the colour rule here.
  outlines    every vector outline point of the tile (spec 'lines' items inside the tile rectangle), mapped back to
              brain mm, vs the iso-lines recomputed here (indicator -> interpolation -> lazy 1-ring smoothing as
              recorded -> marching triangles at the level -> projection, visible points): median distance <= 1 mm;
              p95 / max and the reverse direction reported. White items = under-strokes: polylines equal to an ink item.
  cortex outline  (tiles with a 'silhouette' record, FigS9 cross-talk; CHK-FIG stage 1A F2) items of the recorded
              colour / width vs the boundary pixels of the projected-surface mask above: median <= 2 px, reverse
              p95 <= 3 px, item count as recorded; these items are excluded from the outline check.
Writes $M/check/accept_cortex_v4.json. Usage: accept_cortex_v4.py [panel ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
M = V / "figures/matlab_v4"
F = V / "figures/v4"
sys.path.insert(0, str(M / "code"))
import xcheck_cortex as XC  # noqa: E402  (interp_matrix, vertex_normals, truth_display, lut_from_figlib, md5)
import nibabel as nib  # noqa: E402
import mne  # noqa: E402

GRP = V / "real/results/group"
E17 = V / "real/q2mod/results/e17"
EXB = V / "sim/q2mod/results"
Q2C = V / "sim/q2mod/cache"
SIMRES = V / "sim/results"
SURF = R / "subjects/fsaverage/surf"
SRC = R / "analysis/corrected_MEG_anatomical_geometry_v1/fsaverage-ico4-src.fif"
W4 = M / "work/v4"
CELLS = ["HG_15|uniform|E2", "HG_15|pure_pattern|E2", "STG_15|uniform|E2", "STG_15|pure_pattern|E2"]
METHODS = ["U1", "M1", "M2", "M2d"]
NS, NT = 2562, 5124
LIFT_MM = 0.35
GYRUS = np.array([0xd4] * 3) / 255
SULCUS = np.array([0xa8] * 3) / 255
SEQ = XC.lut_from_figlib("SEQ_BLUE")
DIV = XC.lut_from_figlib("DIV_STOPS")


def geometry():
    src = mne.read_source_spaces(str(SRC), verbose=False)
    G = {}
    for k, h in enumerate(("lh", "rh")):
        vi, f = nib.freesurfer.read_geometry(str(SURF / f"{h}.inflated"))
        vs, _ = nib.freesurfer.read_geometry(str(SURF / f"{h}.sphere"))
        sulc = nib.freesurfer.read_morph_data(str(SURF / f"{h}.sulc"))
        assert np.array_equal(src[k]["vertno"], np.arange(NS))
        ut = np.asarray(src[k]["use_tris"])
        ut = np.searchsorted(src[k]["vertno"], ut)
        Wm, nfb = XC.interp_matrix(vs, ut, NS)
        n = vi.shape[0]
        e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(float)
        deg = np.asarray(A.sum(1)).ravel()
        Asm = coo_matrix(A).tocsr().multiply(1.0 / deg[:, None]).tocsr()
        if h == "lh":
            u, v, d, w = -vi[:, 1], vi[:, 2], vi[:, 0], np.array([-1.0, 0, 0])
        else:
            u, v, d, w = vi[:, 1], vi[:, 2], -vi[:, 0], np.array([1.0, 0, 0])
        Nv = XC.vertex_normals(vi, f)
        shade = np.minimum(1, 0.45 + 0.60 * np.abs(Nv @ w))
        grey = np.where((sulc > 0)[:, None], SULCUS, GYRUS) * shade[:, None]
        cen = np.c_[u[f].mean(1), v[f].mean(1)]
        rad = float(np.max(np.hypot(u[f] - cen[:, [0]], v[f] - cen[:, [1]])))
        G[h] = dict(X=vi, F=f, W=Wm, A=A, Asm=Asm, u=u, v=v, d=d, grey=grey, use_tris=ut, n_fallback=nfb, N=Nv,
                    tri_tree=cKDTree(cen), tri_rad=rad)
    return G


def visible_exact(g, pu, pv, pd, tol=0.5):
    """Depth test of projected points against the mesh (independent of MV4_VISIBLE): for every triangle whose
    projection contains the point (candidates from a KD-tree of projected centroids, barycentric test), the depth is
    interpolated; the point is visible if its depth is at most the nearest surface depth + tol (mm), or if no triangle
    covers it (outside the silhouette: nothing in front; MAP_SPEC_V4 1.6 visibility rule)."""
    F_ = g["F"]
    cand = g["tri_tree"].query_ball_point(np.c_[pu, pv], r=g["tri_rad"] + 1e-9)
    vis = np.ones(len(pu), bool)
    for i, c in enumerate(cand):
        if not c:
            continue
        t = F_[np.asarray(c)]
        ax, ay = g["u"][t[:, 0]], g["v"][t[:, 0]]
        bx, by = g["u"][t[:, 1]] - ax, g["v"][t[:, 1]] - ay
        cx, cy = g["u"][t[:, 2]] - ax, g["v"][t[:, 2]] - ay
        px, py = pu[i] - ax, pv[i] - ay
        det = bx * cy - by * cx
        ok = np.abs(det) > 1e-12
        l1 = np.where(ok, (px * cy - py * cx) / np.where(ok, det, 1), -1)
        l2 = np.where(ok, (bx * py - by * px) / np.where(ok, det, 1), -1)
        inside = ok & (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
        if not inside.any():
            continue                                     # uncovered: visible
        dz = (1 - l1 - l2) * g["d"][t[:, 0]] + l1 * g["d"][t[:, 1]] + l2 * g["d"][t[:, 2]]
        vis[i] = pd[i] <= dz[inside].min() + tol
    return vis


def tri_mask(G, h, px, xl, yl):
    g = G[h]
    Wp, Hp = int(px[0]), int(px[1])
    cx = (g["u"] - xl[0]) / (xl[1] - xl[0]) * Wp
    cy = (yl[1] - g["v"]) / (yl[1] - yl[0]) * Hp
    im = Image.new("L", (Wp, Hp), 0)
    dr = ImageDraw.Draw(im)
    P = np.c_[cx, cy]
    for t in g["F"]:
        dr.polygon([tuple(P[t[0]]), tuple(P[t[1]]), tuple(P[t[2]])], fill=255)
    return np.asarray(im) > 0


def isoline_points(G, h, f_hi, level):
    g = G[h]
    F_ = g["F"]
    s = f_hi >= level
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ia, ib = F_[:, a], F_[:, b]
        m = s[ia] != s[ib]
        ia, ib = ia[m], ib[m]
        t = (level - f_hi[ia]) / (f_hi[ib] - f_hi[ia])
        n = g["N"][ia] + t[:, None] * (g["N"][ib] - g["N"][ia])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        # same display rule as the renderer (MAP_SPEC_V4 1.6): iso-line lifted 0.35 mm along the surface normal
        pts.append(g["X"][ia] + t[:, None] * (g["X"][ib] - g["X"][ia]) + LIFT_MM * n)
    P = np.unique(np.round(np.vstack(pts), 6), axis=0) if pts else np.zeros((0, 3))
    return P


def project(h, P):
    if h == "lh":
        return -P[:, 1], P[:, 2], P[:, 0]
    return P[:, 1], P[:, 2], -P[:, 0]


# ------------------------------------------------------------------ expected tiles per panel
def tiles_fig2e(mod, vals):
    mj = json.loads((SIMRES / f"fig2d_maps_{mod}.json").read_text())
    mz = np.load(SIMRES / f"fig2d_maps_{mod}.npz", allow_pickle=False)
    pm = {}
    for m_ in ("meg", "eeg"):
        jj = json.loads((SIMRES / f"fig2d_maps_{m_}.json").read_text())
        zz = np.load(SIMRES / f"fig2d_maps_{m_}.npz", allow_pickle=False)
        pm[m_] = max(float(np.max(np.asarray(zz[f"{c}|selected|{m}"], float) / jj["cells"][c]["thresholds"][m]))
                     for c in CELLS for m in METHODS)
    vmax = max(pm.values())
    out = {}
    for tr in vals["tiles"]:
        c, m = tr["cell"], tr["method"]
        assert c in CELLS and m in METHODS and tr["name"] == c.replace("|", "_") + "_" + m, tr["name"]
        r = np.asarray(mz[f"{c}|selected|{m}"], float) / float(mj["cells"][c]["thresholds"][m])
        truth = np.asarray(mz[f"{c}|truth"], bool)
        out[tr["name"]] = dict(vals=r, rule="ge", thr=0.5, mask=None, lut=SEQ, clim=(0.5, vmax), kind="seq",
                               outl=[("truth_display", truth, 0.5, 20), ("ratio", r, 1.0, 0)],
                               source=f"fig2d_maps_{mod}.npz {c}|selected|{m} / thresholds")
    return out, {"vmax": vmax, "panel_max": pm}


def tiles_fig3a(vals):
    zb = np.load(EXB / "expB_maps.npz")
    zq = np.load(Q2C / "q2_group.npz")
    ratio = np.asarray(zb["gen_sens_ratio_EEGpertGM_MEG_db"], float)
    patch = {}
    for s in ("HG", "STG", "IFG"):
        p = np.zeros(NT, bool)
        p[np.asarray(zq[f"patchfs_{s}_15"], int)] = True
        patch[s] = p
    out = {"ratio_db": dict(vals=ratio, rule="finite", mask=None, lut=DIV, clim=(-10, 10), kind="div",
                               outl=[("plain", patch[s], 0.5, 20) for s in ("HG", "STG", "IFG")],
                               source="expB_maps.npz gen_sens_ratio_EEGpertGM_MEG_db")}
    for s in ("HG", "STG", "IFG"):
        ol = [("plain", patch[s], 0.5, 20)]
        for op in ("MEG", "EEG", "JOINT"):
            f = np.asarray(zb[f"psfmean_{op}_{s}_15"], float)
            ol.append(("truth_display", f >= 0.5 * np.nanmax(f), 0.5, 20))
        out[f"psf_{s}"] = dict(vals=np.zeros(NT), rule="none", mask=None, lut=SEQ, clim=(0, 1), kind="seq", outl=ol,
                                  source=f"q2_group.npz patchfs_{s}_15; expB_maps.npz psfmean_*_{s}_15")
    return out, {}


def tiles_figS2(vals):
    z = np.load(GRP / "C4_maps.npz")
    per = np.asarray(z["crossnobis_A1_per_participant"], float)
    subs = [str(x) for x in z["crossnobis_A1_subjects"]]
    vm = float(np.nanmax(np.abs(per)))
    out = {}
    for i, s in enumerate(subs):
        for h in ("lh", "rh"):
            out[f"{s}_{h}"] = dict(vals=per[i], rule="finite", mask=None, lut=DIV, clim=(-vm, vm), kind="div", outl=[],
                                   source=f"C4_maps.npz crossnobis_A1_per_participant[{i}]")
    return out, {"vmax": vm}


def cluster_outl(sets, styles):
    sets = np.asarray(sets, bool).reshape(-1, NT)
    return [("plain", sets[k], 0.5, 0) for k in range(sets.shape[0])]


def tiles_figS7(vals):
    z = np.load(GRP / "theory_c4_maps.npz")
    j = json.loads((GRP / "group_theory_c4.json").read_text())
    D = sio.loadmat(W4 / "figS7_inputs.mat", squeeze_me=True)
    layers = [str(x) for x in np.atleast_1d(D["layers"])]
    out = {}
    k = 0
    for d, code in (("crossnobis", "M2"), ("correlation", "M1")):
        for ly in layers:
            key = f"{d}/{ly}/window_{json.dumps(j['c4_window_ms'])}"
            t = np.asarray(z[f"{d}_{ly}_t"], float)
            mask = np.isfinite(t) & (np.abs(t) >= j[key]["threshold_t"])
            ol = cluster_outl(D["sets"][k], D["styles"][k])
            for h in ("lh", "rh"):
                out[f"{code}_{ly}_{h}"] = dict(vals=t, rule="finite", mask=mask, lut=DIV, clim=(-6, 6), kind="div", outl=ol,
                                              source=f"theory_c4_maps.npz {d}_{ly}_t; {key}")
            k += 1
    return out, {}


def tiles_figS9(vals):
    ze = np.load(E17 / "e17_maps.npz")
    je = json.loads((E17 / "group_e17.json").read_text())
    z4 = np.load(GRP / "C4_maps.npz")
    j4 = json.loads((GRP / "group_c4.json").read_text())
    zr = np.load(GRP / "srcregr_maps.npz")
    jr = json.loads((GRP / "group_srcregr.json").read_text())
    zc = np.load(GRP / "group_ctf_maps.npz")
    D = sio.loadmat(W4 / "figS9_inputs.mat", squeeze_me=True)
    we = json.dumps(je["c4_window_ms"])
    wk = [k for k in j4 if k.startswith("crossnobis/A1/window_")][0].split("/")[-1]
    rsa, k = [], 0
    for it in ("A1", "B1", "A1_minus_B1"):
        for m in ("M1", "M2d", "M2e", "M2"):
            if m == "M2":
                res = j4[f"crossnobis/{it}/{wk}"]
                t, mu = np.asarray(z4[f"crossnobis_{it}_t"], float), np.asarray(z4[f"crossnobis_{it}_mean"], float)
            else:
                res = je[f"{m}/{it}/window_{we}"]
                t, mu = np.asarray(ze[f"{m}_{it}_t"], float), np.asarray(ze[f"{m}_{it}_mean"], float)
            sh = np.isfinite(t) & np.isfinite(mu) & (np.abs(t) >= res["threshold_t"])
            rsa.append((f"{m}_{it}", mu, sh, cluster_outl(D["sets"][k], D["styles"][k])))
            k += 1
    vr = max(float(np.abs(mu[sh]).max()) for _, mu, sh, _ in rsa if sh.any())
    valid = np.asarray(zr["valid_all"], bool)
    enc = []
    for it in ("A1", "B1"):
        res = jr[f"{it}/{wk}"]
        t, mu = np.asarray(zr[f"{it}_t"], float), np.asarray(zr[f"{it}_mean"], float)
        sh = np.isfinite(t) & np.isfinite(mu) & (np.abs(t) >= res["threshold_t"]) & valid
        enc.append((f"encoding_{it}", mu, sh, cluster_outl(D["sets"][k], D["styles"][k])))
        k += 1
    ve = max(float(np.abs(mu[sh]).max()) for _, mu, sh, _ in enc if sh.any())
    ctf = [(f"ctf_{r}", np.asarray(zc[f"{r}__vertexmean_energy__mean"], float) * 1e3) for r in ("HG", "STG")]
    vc = max(float(np.nanmax(c)) for _, c in ctf)
    out = {}
    for h in ("lh", "rh"):
        for nm, mu, sh, ol in rsa:
            out[f"{nm}_{h}"] = dict(vals=mu, rule="finite", mask=sh, lut=DIV, clim=(-vr, vr), kind="div", outl=ol, source=nm)
        for nm, mu, sh, ol in enc:
            out[f"{nm}_{h}"] = dict(vals=mu, rule="finite", mask=sh, lut=DIV, clim=(-ve, ve), kind="div", outl=ol, source=nm)
        for nm, c in ctf:
            out[f"{nm}_{h}"] = dict(vals=c, rule="finite", mask=None, lut=SEQ, clim=(0, vc), kind="seq", outl=[], source=nm)
    return out, {"vmax_rsa": vr, "vmax_enc": ve, "ctf_max": vc, "n_without_data": int((~valid).sum())}


# ------------------------------------------------------------------ checks
def assign_lines(spec, tiles):
    """Each 'lines' item goes to the tile whose rectangle contains its median point (outline items); the rest (keys,
    swatches) are counted as outside the tiles."""
    out, n_free = {}, 0
    for it in spec["items"]:
        if it["type"] != "lines":
            continue
        P = np.vstack([np.asarray(p, float).reshape(-1, 2) for p in it["polylines"]])
        mx, my = np.median(P[:, 0]), np.median(P[:, 1])
        hit = [t["name"] for t in tiles if t["rect_mm"][0] <= mx <= t["rect_mm"][0] + t["rect_mm"][2]
               and t["rect_mm"][1] <= my <= t["rect_mm"][1] + t["rect_mm"][3]]
        assert len(hit) <= 1, hit
        if hit:
            out.setdefault(hit[0], []).append((P, list(it["color"]), float(it["lw"])))
        else:
            n_free += 1
    return out, n_free


def check_tile(G, pkg, spec, tr, ex, sil_cache, tile_lines):
    h = tr["hemi"]
    g = G[h]
    off = 0 if h == "lh" else NS
    rec = {"name": tr["name"], "source": ex["source"]}
    f = pkg / tr["file"]
    rec["raster_md5_equal"] = XC.md5(f) == tr["md5"]
    img = np.asarray(Image.open(f).convert("RGB"))
    Hp, Wp = img.shape[:2]
    assert [Wp, Hp] == [int(x) for x in tr["px"]]
    xl, yl = [float(x) for x in tr["xlim"]], [float(x) for x in tr["ylim"]]
    rec["clim_equal"] = bool(np.allclose(tr["clim"], ex["clim"], rtol=0, atol=1e-9))
    ico = np.asarray(ex["vals"], float)[off:off + NS]
    vhi = g["W"] @ ico
    if ex["rule"] == "ge":
        show = np.nan_to_num(vhi, nan=-np.inf) >= ex["thr"]
    elif ex["rule"] == "finite":
        show = np.isfinite(vhi)
    else:
        show = np.zeros(vhi.size, bool)
    if ex["mask"] is not None:
        show &= (g["W"] @ np.asarray(ex["mask"], float)[off:off + NS]) >= 0.5
    rec["n_ico4_coloured_expected"] = int(show[:NS].sum())
    rec["n_ico4_coloured_recorded"] = int(tr["n_ico4_coloured"])
    rec["count_equal"] = rec["n_ico4_coloured_expected"] == rec["n_ico4_coloured_recorded"]
    # silhouette
    ck = (h, Wp, Hp, round(xl[0], 9), round(xl[1], 9), round(yl[0], 9), round(yl[1], 9))
    if ck not in sil_cache:
        sil_cache[ck] = tri_mask(G, h, (Wp, Hp), xl, yl)
    pm = sil_cache[ck]
    rs = np.any(img < 250, axis=2)
    rec["silhouette_iou"] = XC.iou(rs, pm)
    rec["silhouette_iou_flip_ud"] = XC.iou(rs, pm[::-1])
    rec["silhouette_iou_flip_ap"] = XC.iou(rs, pm[:, ::-1])
    rec["silhouette_pass"] = rec["silhouette_iou"] >= 0.95 and rec["silhouette_iou"] - max(rec["silhouette_iou_flip_ud"],
                                                                                             rec["silhouette_iou_flip_ap"]) >= 0.05
    # window recomputed here: surface bounds + 2 mm, widened to the tile's aspect ratio
    ub, vb = (g["u"].min(), g["u"].max()), (g["v"].min(), g["v"].max())
    uw, vh = ub[1] - ub[0] + 4, vb[1] - vb[0] + 4
    asp = float(tr["rect_mm"][2]) / float(tr["rect_mm"][3])
    if uw / vh > asp:
        vh = uw / asp
    else:
        uw = vh * asp
    xe = [(ub[0] + ub[1]) / 2 - uw / 2, (ub[0] + ub[1]) / 2 + uw / 2]
    ye = [(vb[0] + vb[1]) / 2 - vh / 2, (vb[0] + vb[1]) / 2 + vh / 2]
    rec["window_maxdiff_mm"] = float(max(np.abs(np.r_[xe, ye] - np.r_[xl, yl])))
    rec["window_pass"] = rec["window_maxdiff_mm"] < 1e-6
    rec["dpi_min"] = float(min(Wp / (float(tr["rect_mm"][2]) / 25.4), Hp / (float(tr["rect_mm"][3]) / 25.4)))
    # z-buffer of the projected vertices
    col = np.rint((g["u"] - xl[0]) / (xl[1] - xl[0]) * Wp - 0.5).astype(int)
    row = np.rint((yl[1] - g["v"]) / (yl[1] - yl[0]) * Hp - 0.5).astype(int)
    inb = (col >= 0) & (col < Wp) & (row >= 0) & (row < Hp)
    zb = np.full((Hp, Wp), np.inf)
    np.minimum.at(zb, (row[inb], col[inb]), g["d"][inb])
    zmin = ndimage.minimum_filter(zb, size=3, mode="nearest")
    vis = np.zeros(vhi.size, bool)
    vis[inb] = g["d"][inb] <= zmin[row[inb], col[inb]] + 1.0
    # uniform regions: vertex and every 1-ring neighbour share the coloured / grey state
    A = g["A"]
    nshow = A @ show.astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    uni = (show & (nshow == deg)) | (~show & (nshow == 0))
    # silhouette edge: keep vertices whose 3 x 3 pixel neighbourhood is inside the projected surface
    inner = ndimage.binary_erosion(pm, iterations=2)
    sel = vis & uni & inb
    sel[inb] &= inner[row[inb], col[inb]]
    pix = img[row[sel], col[sel]].astype(float) / 255
    cs = sel & show
    c0, c1 = ex["clim"]
    ref = c1 if ex["kind"] == "seq" else (c1 - c0) / 2
    if cs.any():
        pc = img[row[cs], col[cs]].astype(float)
        lut255 = ex["lut"] * 255
        idx = cKDTree(lut255).query(pc)[1]
        vread = c0 + (idx + 0.5) / len(ex["lut"]) * (c1 - c0)
        vt = vhi[cs]
        clipped = (vt < c0) | (vt > c1)
        err = np.abs(vread - vt)[~clipped] / ref
        rec["readback"] = {"n_vertices": int((~clipped).sum()), "n_clipped_excluded": int(clipped.sum()),
                           "median_frac": float(np.median(err)) if err.size else None,
                           "p90_frac": float(np.percentile(err, 90)) if err.size else None,
                           "share_gt_10pct": float(np.mean(err > 0.10)) if err.size else None, "ref": ref}
        rec["readback"]["pass"] = (rec["readback"]["median_frac"] is None) or rec["readback"]["median_frac"] <= 0.05
    else:
        rec["readback"] = {"n_vertices": 0, "pass": True}
    gs = sel & ~show
    if gs.any():
        dgr = np.abs(img[row[gs], col[gs]].astype(float) / 255 - g["grey"][gs]).max(1) * 255
        rec["grey_readback"] = {"n_vertices": int(gs.sum()), "median_abs_diff_255": float(np.median(dgr)),
                                "p90_abs_diff_255": float(np.percentile(dgr, 90))}
    # outlines
    x0, y0, w, hh = [float(q) for q in tr["rect_mm"]]
    items = tile_lines.get(tr["name"], [])
    # cortex outline of tiles without a grey underlay (FigS9 cross-talk, CHK-FIG stage 1A F2): items of the recorded
    # colour and width, checked against the boundary of the independent projected-surface mask pm
    if "silhouette" in tr:
        sr = tr["silhouette"]
        sc = np.array([int(sr["color"][i:i + 2], 16) for i in (1, 3, 5)]) / 255
        is_sil = [np.allclose(c, sc, atol=1e-6) and abs(lw - float(sr["lw"])) < 1e-9 for P, c, lw in items]
        sil = [P for (P, c, lw), k in zip(items, is_sil) if k]
        items = [it for it, k in zip(items, is_sil) if not k]
        edge = pm & ~ndimage.binary_erosion(pm)
        er, ec = np.nonzero(edge)
        E_mm = np.c_[x0 + (ec + 0.5) / Wp * w, y0 + (er + 0.5) / Hp * hh]
        if sil:
            Sp = np.vstack(sil)
            d1, _ = cKDTree(E_mm).query(Sp)
            d2, _ = cKDTree(Sp).query(E_mm)
            px_mm = w / Wp
            rec["silhouette_outline"] = {"n_items": len(sil), "n_items_recorded": int(sr["n_items"]), "n_points": int(len(Sp)),
                                         "px_mm": float(px_mm), "median_mm": float(np.median(d1)), "max_mm": float(d1.max()),
                                         "reverse_p95_mm": float(np.percentile(d2, 95)), "reverse_max_mm": float(d2.max())}
            rec["silhouette_outline"]["pass"] = bool(len(sil) == int(sr["n_items"]) and np.median(d1) <= 2 * px_mm
                                                     and np.percentile(d2, 95) <= 3 * px_mm)
        else:
            rec["silhouette_outline"] = {"n_items": 0, "n_items_recorded": int(sr["n_items"]), "pass": False}
    # white under-strokes (two-tone outlines, Fig3a patch union): each must repeat an ink item's polylines exactly
    under = [P for P, c, lw in items if np.allclose(c, [1, 1, 1])]
    pts = [P for P, c, lw in items if not np.allclose(c, [1, 1, 1])]
    rec["n_under_strokes"] = len(under)
    rec["under_strokes_match_ink"] = all(any(P.shape == Q.shape and np.array_equal(P, Q) for Q in pts) for P in under)
    rec["n_line_items"] = len(pts)
    ol_rec = tr["outlines"] if isinstance(tr["outlines"], list) else [tr["outlines"]]
    rec["n_line_items_recorded"] = sum(int(o["n_runs"]) >= 1 for o in ol_rec)   # MV4_SPEC_LINES writes no item without runs
    ctrl = []
    for kind, ind, level, sm in ex["outl"]:
        ind = np.asarray(ind)[off:off + NS]
        if kind == "truth_display":
            ind, _ = XC.truth_display(np.asarray(ind, bool), g["use_tris"])
        fh = g["W"] @ np.asarray(ind, float)
        if not np.any(np.asarray(ind, float) >= level):
            continue
        for _ in range(sm):
            fh = 0.5 * fh + 0.5 * (g["Asm"] @ fh)
        P3 = isoline_points(G, h, fh, level)
        if len(P3):
            uu, vv, dd = project(h, P3)
            cc = np.rint((uu - xl[0]) / (xl[1] - xl[0]) * Wp - 0.5).astype(int)
            rr = np.rint((yl[1] - vv) / (yl[1] - yl[0]) * Hp - 0.5).astype(int)
            vv_ = visible_exact(g, uu, vv, dd, 0.5)
            ctrl.append(np.c_[uu, vv][vv_])
    if pts:
        D = np.vstack(pts)
        bu = xl[0] + (D[:, 0] - x0) / w * (xl[1] - xl[0])
        bv = yl[1] - (D[:, 1] - y0) / hh * (yl[1] - yl[0])
        Db = np.c_[bu, bv]
        if ctrl and sum(len(c) for c in ctrl):
            C_ = np.vstack(ctrl)
            dd, _ = cKDTree(C_).query(Db)
            rd, _ = cKDTree(Db).query(C_)
            rec["outline"] = {"n_points_drawn": int(len(Db)), "n_control_visible": int(len(C_)),
                              "median_mm": float(np.median(dd)), "p95_mm": float(np.percentile(dd, 95)), "max_mm": float(dd.max()),
                              "reverse_median_mm": float(np.median(rd)), "reverse_p95_mm": float(np.percentile(rd, 95)),
                              "pass": float(np.median(dd)) <= 1.0}
        else:
            rec["outline"] = {"n_points_drawn": int(len(Db)), "n_control_visible": 0, "pass": False}
    else:
        rec["outline"] = {"n_points_drawn": 0, "n_control_visible": int(sum(len(c) for c in ctrl)),
                          "pass": sum(len(c) for c in ctrl) == 0}
    rec["pass"] = bool(rec["raster_md5_equal"] and rec["clim_equal"] and rec["count_equal"] and rec["silhouette_pass"]
                       and rec["window_pass"] and rec["dpi_min"] >= 600 and rec["readback"]["pass"] and rec["outline"]["pass"]
                       and rec["n_line_items"] == rec["n_line_items_recorded"] and rec["under_strokes_match_ink"]
                       and rec.get("silhouette_outline", {"pass": True})["pass"])
    return rec


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    panels = sys.argv[1:] or ["Fig2e", "FigS8", "Fig3a", "FigS2", "FigS7", "FigS9"]
    G = geometry()
    res = {"panels": {}, "n_interp_fallback": {h: G[h]["n_fallback"] for h in G}}
    for pid in panels:
        pkg = F / "maps" / pid
        spec = json.loads((pkg / "spec.json").read_text())
        vals = json.loads((pkg / "values.json").read_text())
        if pid in ("Fig2e", "FigS8"):
            ex, info = tiles_fig2e("meg" if pid == "Fig2e" else "eeg", vals)
        elif pid == "Fig3a":
            ex, info = tiles_fig3a(vals)
        elif pid == "FigS2":
            ex, info = tiles_figS2(vals)
        elif pid == "FigS7":
            ex, info = tiles_figS7(vals)
        else:
            ex, info = tiles_figS9(vals)
        tiles = vals["tiles"]
        assert len(tiles) == len(ex), (pid, len(tiles), len(ex))
        sil = {}
        tl, n_free = assign_lines(spec, tiles)
        recs = [check_tile(G, pkg, spec, tr, ex[tr["name"]], sil, tl) for tr in tiles]
        rb = [r["readback"]["median_frac"] for r in recs if r["readback"].get("median_frac") is not None]
        od = [r["outline"]["median_mm"] for r in recs if "median_mm" in r["outline"]]
        res["panels"][pid] = {"n_tiles": len(recs), "info": info, "pass": all(r["pass"] for r in recs),
                              "n_fail": sum(not r["pass"] for r in recs),
                              "readback_median_frac_max": max(rb) if rb else None,
                              "outline_median_mm_max": max(od) if od else None,
                              "silhouette_iou_min": min(r["silhouette_iou"] for r in recs),
                              "n_line_items_outside_tiles": n_free,
                              "tiles": recs, "spec_md5": XC.md5(pkg / "spec.json"), "values_md5": XC.md5(pkg / "values.json")}
        p = res["panels"][pid]
        print(pid, "pass", p["pass"], "fail", p["n_fail"], "readback max median", p["readback_median_frac_max"],
              "outline max median", p["outline_median_mm_max"], "IoU min", round(p["silhouette_iou_min"], 4), flush=True)
    res["pass_all"] = all(p["pass"] for p in res["panels"].values())
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": XC.md5(code), "xcheck_cortex_md5": XC.md5(Path(XC.__file__)),
                         "start_utc": t0, "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tag = "_".join(panels) if sys.argv[1:] else "all"
    (M / "check" / f"accept_cortex_v4_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print("pass_all", res["pass_all"])


if __name__ == "__main__":
    main()
