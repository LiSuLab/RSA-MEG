#!/usr/bin/env python3
"""CHK-FIG: pixel-level check of the Fig 2e cortex tiles, independent of the MATLAB code.

Inputs: my own ratios (chk_fig2e_ratios.npz, from chk_fig2e.py), FreeSurfer fsaverage surfaces read with nibabel,
the rendered PNGs in figures/matlab_v4/out. Own orthographic projection for each view (lh lateral / rh medial:
camera at -x, screen right = -y; lh medial / rh lateral: camera at +x, screen right = +y), own z-buffer, own vertex
normals, own colour table (figlib stops), own lighting fit. Per tile:
  * silhouette IoU for the expected view vs anterior-posterior and up-down flipped projections
  * landmark: frontal / occipital pole columns
  * at visible ico4 vertices: observed pixel vs expected lit colour (identity vs AP-flipped sampling);
    gyrus/sulcus classification of uncoloured vertices; decoded ratio of coloured vertices vs my ratio
  * truth outline: dark-line pixels vs the projected truth boundary (the cell's truth vs the other site's truth)
Writes $V/figures/chk_fig/out/chk_cortex.json
"""
import hashlib
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
MO = V / "figures/matlab_v4/out"
OUT = V / "figures/chk_fig/out"
SURF = R / "subjects/fsaverage/surf"
PXMM = 600 / 25.4
SEQ = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#08264f"]
LUT = LinearSegmentedColormap.from_list("s", SEQ, N=256)(np.linspace(0, 1, 256))[:, :3]
GY = np.array([0xd4] * 3) / 255.0
SU = np.array([0xa8] * 3) / 255.0
CELLS = ["HG_15|uniform|E2", "HG_15|pure_pattern|E2", "STG_15|uniform|E2", "STG_15|pure_pattern|E2"]
METHODS = ["U1", "M1", "M2", "M2d"]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def normals(Vx, F):
    fn = np.cross(Vx[F[:, 1]] - Vx[F[:, 0]], Vx[F[:, 2]] - Vx[F[:, 0]])
    N = np.zeros_like(Vx)
    for j in range(3):
        np.add.at(N, F[:, j], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    if np.mean(np.sum(N * (Vx - Vx.mean(0)), 1)) < 0:
        N = -N
    return N


def load_hemi(h):
    out = {}
    for s in ("inflated", "pial", "sphere", "white"):
        rr, F = nib.freesurfer.read_geometry(str(SURF / f"{h}.{s}"))
        out[s] = rr
    out["F"] = F
    out["sulc"] = nib.freesurfer.read_morph_data(str(SURF / f"{h}.sulc"))
    U = out["sphere"] / np.linalg.norm(out["sphere"], axis=1, keepdims=True)
    out["nn_ico"] = cKDTree(U[:2562]).query(U)[1]          # nearest ico4 vertex of every full-res vertex (sphere)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    out["edges"] = np.unique(np.sort(e, 1), axis=0)
    out["normals"] = {s: normals(out[s], F) for s in ("inflated", "pial")}
    return out


def boundary(lab, edges):
    b = np.zeros(lab.size, bool)
    d = lab[edges[:, 0]] != lab[edges[:, 1]]
    b[edges[d, 0]] = True
    b[edges[d, 1]] = True
    return b & lab


def view_uvd(Vx, hemi, view):
    key = f"{hemi}_{view}"
    if key in ("lh_lateral", "rh_medial"):          # MATLAB view(-90, 0): camera at -x
        return -Vx[:, 1], Vx[:, 2], Vx[:, 0], np.array([-1.0, 0, 0])
    return Vx[:, 1], Vx[:, 2], -Vx[:, 0], np.array([1.0, 0, 0])


def splat(rows, cols, depth, shape):
    zb = np.full(shape, np.inf)
    ok = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    np.minimum.at(zb, (rows[ok], cols[ok]), depth[ok])
    return zb


def tile_check(img, box_mm, Hm, hemi, view, surf, ratio_h, truth_h, ctrl_truth_h, vmax, lit=None):
    x, y, w, h = box_mm
    c0, r0 = int(round(x * PXMM)), int(round(y * PXMM))
    crop = img[r0:r0 + int(round(h * PXMM)), c0:c0 + int(round(w * PXMM))].astype(float) / 255
    sil = ndimage.binary_fill_holes(crop.min(2) < 0.985)
    rr_, cc_ = np.nonzero(sil)
    Vx = Hm[surf]
    Nn = Hm["normals"][surf]
    res = {}
    best = None
    for tag, fu, fv in (("identity", 1, 1), ("AP_flip", -1, 1), ("UD_flip", 1, -1)):
        u, v, d, cam = view_uvd(Vx, hemi, view)
        u, v = fu * u, fv * v
        s_u = (cc_.max() - cc_.min() + 1) / (u.max() - u.min())
        s_v = (rr_.max() - rr_.min() + 1) / (v.max() - v.min())
        s = 0.5 * (s_u + s_v)
        cols0 = cc_.min() - 0.5 + (u - u.min()) * s
        rows0 = rr_.min() - 0.5 + (v.max() - v) * s
        bi = (-1, None, None)
        for dr in (-2, -1, 0, 1, 2):
            for dc in (-2, -1, 0, 1, 2):
                rows = np.floor(rows0 + dr).astype(int)
                cols = np.floor(cols0 + dc).astype(int)
                zb = splat(rows, cols, d, sil.shape)
                mine = ndimage.binary_fill_holes(ndimage.binary_closing(np.isfinite(zb), iterations=2))
                iou = (mine & sil).sum() / (mine | sil).sum()
                if iou > bi[0]:
                    bi = (iou, rows, cols, zb)
        res[f"silhouette_iou_{tag}"] = float(bi[0])
        if tag == "identity":
            res["scale_px_per_mm_u_v"] = [float(s_u), float(s_v)]
            best = (bi[1], bi[2], bi[3], u, v, d, cam, s)
        # colour check at visible ico4 vertices for this sampling (identity uses its own z-buffer; flips sample
        # the observed image at the mirrored projected position of the same vertex)
    rows, cols, zb, u, v, d, cam, s = best
    zmin = ndimage.minimum_filter(np.where(np.isfinite(zb), zb, 1e9), size=3)
    inb = (rows >= 0) & (rows < sil.shape[0]) & (cols >= 0) & (cols < sil.shape[1])
    vis = np.zeros(rows.size, bool)
    vis[inb] = d[inb] <= zmin[rows[inb], cols[inb]] + 1.0
    facing = Nn @ (-cam) if False else np.abs(Nn @ cam)
    dark = (crop.max(2) < 60 / 255) & ((crop.max(2) - crop.min(2)) < 20 / 255)
    near_dark = ndimage.binary_dilation(dark, iterations=3)
    # landmarks
    W_ = Hm["white"]
    fp, op = int(np.argmax(W_[:, 1])), int(np.argmin(W_[:, 1]))
    res["frontal_pole_col"], res["occipital_pole_col"] = int(cols[fp]), int(cols[op])
    res["tile_width_px"] = int(sil.shape[1])
    res["anterior_on"] = "left" if cols[fp] < cols[op] else "right"
    # values on the full-res mesh: nearest-ico4 (Voronoi) labelling for the outline test
    ico = np.arange(2562)
    sel = ico[vis[:2562] & (facing[:2562] > 0.5) & inb[:2562]]
    sel = sel[~near_dark[rows[sel], cols[sel]]]
    r_ = ratio_h[sel]
    sel = sel[(np.abs(r_ - 1) > 0.15)]
    r_ = ratio_h[sel]
    show = r_ > 0
    sul = Hm["sulc"][sel] > 0
    base = np.where(sul[:, None], SU[None], GY[None])
    idx = np.clip(np.floor(np.clip(r_ / vmax, 0, 1) * 256).astype(int), 0, 255)
    C = np.where(show[:, None], LUT[idx], base)
    C = np.where((show & sul)[:, None], C * 0.85, C)
    obs = crop[rows[sel], cols[sel]]
    cosv = facing[sel]
    # lighting fit on the uncoloured vertices: obs / base = ka + kd * cos
    g = ~show
    if lit is None and g.sum() > 20:
        f = (obs[g] / base[g]).mean(1)
        A = np.c_[np.ones(g.sum()), cosv[g]]
        lit = np.linalg.lstsq(A, f, rcond=None)[0]
    ka, kd = (0.3, 0.8) if lit is None else lit
    exp_ = np.clip(C * (ka + kd * cosv)[:, None], 0, 1)
    dif = np.abs(obs - exp_).max(1) * 255
    res["n_ico4_vertices_compared"] = int(sel.size)
    res["n_coloured"] = int(show.sum())
    res["lighting_fit_ka_kd"] = [float(ka), float(kd)]
    res["rgb_maxdiff_median_identity"] = float(np.median(dif))
    res["rgb_maxdiff_p90_identity"] = float(np.percentile(dif, 90))
    # AP-flipped sampling of the observed image (mirror column within the projected bbox)
    cmin, cmax = cols.min(), cols.max()
    colsf = (cmin + cmax - cols[sel]).clip(0, sil.shape[1] - 1)
    obsf = crop[rows[sel], colsf]
    res["rgb_maxdiff_median_AP_flipped_sampling"] = float(np.median(np.abs(obsf - exp_).max(1) * 255))
    # gyrus / sulcus classification of uncoloured vertices
    if g.sum() > 10:
        lvl = ka + kd * cosv[g]
        pg, ps = GY[0] * lvl, SU[0] * lvl
        ob = obs[g].mean(1)
        cls = np.abs(ob - ps) < np.abs(ob - pg)
        res["grey_class_accuracy_identity"] = float(np.mean(cls == sul[g]))
        obf = obsf[g].mean(1)
        clsf = np.abs(obf - ps) < np.abs(obf - pg)
        res["grey_class_accuracy_AP_flipped_sampling"] = float(np.mean(clsf == sul[g]))
        res["n_uncoloured"] = int(g.sum())
    # decode coloured vertices: remove lighting (and the 15 % sulcal darkening), nearest LUT colour
    cs = show & (obs.max(1) < 0.995)
    if cs.sum() > 10:
        fac = (ka + kd * cosv[cs]) * np.where(sul[cs], 0.85, 1.0)
        q = obs[cs] / fac[:, None]
        di = np.linalg.norm(q[:, None, :] - LUT[None], axis=2).argmin(1)
        dec = (di + 0.5) / 256 * vmax
        res["decoded_ratio_vs_mine_pearson"] = float(np.corrcoef(dec, r_[cs])[0, 1])
        res["decoded_ratio_median_abs_err_steps"] = float(np.median(np.abs(dec - r_[cs])) / (vmax / 256))
        res["n_coloured_decoded"] = int(cs.sum())
    res["coloured_vertices_rendered_pure_white_frac"] = float(np.mean(obs[show].min(1) > 0.99)) if show.any() else None
    # truth outline: dark pixels vs the projected Voronoi truth boundary (cell's truth and control truth)
    inner = ndimage.binary_erosion(sil, iterations=6)
    dpx = np.argwhere(dark & inner)
    res["n_dark_line_pixels"] = int(len(dpx))
    for tag, tr in (("truth", truth_h), ("control_other_site_truth", ctrl_truth_h)):
        lab = tr[Hm["nn_ico"]] > 0.5
        b = boundary(lab, Hm["edges"]) & vis & inb & (facing > 0.2)
        if b.sum() == 0 or len(dpx) == 0:
            res[f"outline_{tag}"] = {"n_boundary_visible": int(b.sum())}
            continue
        P = np.c_[rows[b], cols[b]]
        dd, _ = cKDTree(P).query(dpx)
        back, _ = cKDTree(dpx).query(P)
        res[f"outline_{tag}"] = {"n_boundary_visible": int(b.sum()),
                                 "dark_px_to_boundary_median_mm": float(np.median(dd) / s),
                                 "dark_px_within_3mm_frac": float(np.mean(dd / s <= 3)),
                                 "boundary_within_3mm_of_dark_frac": float(np.mean(back / s <= 3))}
    return res, lit


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Z = np.load(OUT / "chk_fig2e_ratios.npz")
    H = {h: load_hemi(h) for h in ("lh", "rh")}
    res = {"inputs_md5": {}}
    vmax = {}
    for mod in ("meg", "eeg"):
        vmax[mod] = max(float(Z[f"{mod}__{c.replace('|', '__')}__{m}"].max()) for c in CELLS for m in METHODS)
    res["vmax"] = vmax
    tiles = []
    lit = None
    for mod in ("meg", "eeg"):
        f = MO / f"fig2e_proto_{mod}.png"
        res["inputs_md5"][f.name] = md5(f)
        img = np.asarray(Image.open(f).convert("RGB"))
        for i, c in enumerate(CELLS):
            other = CELLS[(i + 2) % 4]                     # same code, other site
            tr = Z[f"{mod}__{c.replace('|', '__')}__truth"]
            trc = Z[f"{mod}__{other.replace('|', '__')}__truth"]
            for j, m in enumerate(METHODS):
                r = Z[f"{mod}__{c.replace('|', '__')}__{m}"]
                box = (1 + 22 + j * 19.5, 5 + i * 13.5, 19.5, 13.5)
                o, lit = tile_check(img, box, H["lh"], "lh", "lateral", "inflated", r[:2562], tr[:2562], trc[:2562], vmax[mod], lit)
                o.update(fig=f.name, cell=c, method=m, view="lh lateral inflated")
                tiles.append(o)
    # both-hemisphere demo (MEG, HG-15 pure pattern)
    f = MO / "fig2e_proto_meg_both_hemispheres.png"
    res["inputs_md5"][f.name] = md5(f)
    img = np.asarray(Image.open(f).convert("RGB"))
    c = "HG_15|pure_pattern|E2"
    tr = Z[f"meg__{c.replace('|', '__')}__truth"]
    trc = Z[f"meg__STG_15__pure_pattern__E2__truth"]
    views = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
    for j, m in enumerate(METHODS):
        r = Z[f"meg__{c.replace('|', '__')}__{m}"]
        for k, (h, vw) in enumerate(views):
            off = 0 if h == "lh" else 2562
            box = (1 + 10 + k * 19.5, 5 + j * 13.5, 19.5, 13.5)
            o, _ = tile_check(img, box, H[h], h, vw, "inflated", r[off:off + 2562], tr[off:off + 2562], trc[off:off + 2562], vmax["meg"], lit)
            o.update(fig=f.name, cell=c, method=m, view=f"{h} {vw} inflated")
            tiles.append(o)
    # pial variant (MEG, HG-15 uniform)
    f = MO / "fig2e_proto_meg_pial_variant.png"
    res["inputs_md5"][f.name] = md5(f)
    img = np.asarray(Image.open(f).convert("RGB"))
    c = "HG_15|uniform|E2"
    tr = Z[f"meg__{c.replace('|', '__')}__truth"]
    trc = Z[f"meg__STG_15__uniform__E2__truth"]
    for j, m in enumerate(METHODS):
        r = Z[f"meg__{c.replace('|', '__')}__{m}"]
        box = (1 + 10 + j * 19.5, 5, 19.5, 13.5)
        o, _ = tile_check(img, box, H["lh"], "lh", "lateral", "pial", r[:2562], tr[:2562], trc[:2562], vmax["meg"], lit)
        o.update(fig=f.name, cell=c, method=m, view="lh lateral pial")
        tiles.append(o)
    res["tiles"] = tiles
    keys = ["silhouette_iou_identity", "silhouette_iou_AP_flip", "silhouette_iou_UD_flip", "rgb_maxdiff_median_identity",
            "rgb_maxdiff_median_AP_flipped_sampling", "grey_class_accuracy_identity", "grey_class_accuracy_AP_flipped_sampling",
            "decoded_ratio_vs_mine_pearson", "decoded_ratio_median_abs_err_steps", "coloured_vertices_rendered_pure_white_frac"]
    summ = {}
    for k in keys:
        vals = [t[k] for t in tiles if t.get(k) is not None]
        summ[k] = {"min": float(np.min(vals)), "median": float(np.median(vals)), "max": float(np.max(vals)), "n": len(vals)}
    for tag in ("truth", "control_other_site_truth"):
        vals = [t[f"outline_{tag}"].get("dark_px_to_boundary_median_mm") for t in tiles if t[f"outline_{tag}"].get("dark_px_to_boundary_median_mm") is not None]
        summ[f"outline_{tag}_median_mm"] = {"min": float(np.min(vals)), "median": float(np.median(vals)), "max": float(np.max(vals)), "n": len(vals)}
        vals = [t[f"outline_{tag}"].get("dark_px_within_3mm_frac") for t in tiles if t[f"outline_{tag}"].get("dark_px_within_3mm_frac") is not None]
        summ[f"outline_{tag}_dark_within_3mm_frac"] = {"min": float(np.min(vals)), "median": float(np.median(vals)), "max": float(np.max(vals))}
    summ["anterior_side_by_view"] = sorted({(t["view"], t["anterior_on"]) for t in tiles})
    res["summary"] = summ
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": md5(code), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "inputs_md5_ratios": md5(OUT / "chk_fig2e_ratios.npz")}
    (OUT / "chk_cortex.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
