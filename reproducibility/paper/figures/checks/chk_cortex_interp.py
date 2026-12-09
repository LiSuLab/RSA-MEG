#!/usr/bin/env python3
"""CHK-FIG: is the ico4 -> full-resolution value transfer in the rendered Fig 2e tiles linear (barycentric)?

At visible non-ico4 vertices where linear (barycentric on the ico4 triangle, gnomonic) and nearest-ico4 (piecewise
constant) values differ by > 10 % of vmax, compare the observed pixel with the expected lit colour under each rule.
Also: MNE Vectorview selections vs device x (left/right convention of the MEG positions).
Reuses my own chk_cortex.py helpers. Writes $V/figures/chk_fig/out/chk_cortex_interp.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import chk_cortex as cc  # noqa: E402

R = cc.R
SRC = R / "analysis/corrected_MEG_anatomical_geometry_v1/fsaverage-ico4-src.fif"


def bary_weights(U, Uc, tris):
    """Linear (barycentric, gnomonic) weights of every full-res unit vector U in the ico4 triangulation."""
    inc = [[] for _ in range(len(Uc))]
    for t, tri in enumerate(tris):
        for v in tri:
            inc[v].append(t)
    _, nn = cKDTree(Uc).query(U, k=3)
    T = np.full(len(U), -1)
    Wt = np.zeros((len(U), 3))
    for k in range(3):
        todo = np.flatnonzero(T < 0)
        for i in todo:
            for t in inc[nn[i, k]]:
                M = Uc[tris[t]].T
                lam = np.linalg.solve(M, U[i])
                if np.all(lam >= -1e-9):
                    T[i] = t
                    Wt[i] = lam / lam.sum()
                    break
    return T, Wt


def main():
    import mne
    src = mne.read_source_spaces(SRC, verbose=False)
    Z = np.load(cc.OUT / "chk_fig2e_ratios.npz")
    Hm = cc.load_hemi("lh")
    U = Hm["sphere"] / np.linalg.norm(Hm["sphere"], axis=1, keepdims=True)
    tris = np.asarray(src[0]["use_tris"])
    T, Wt = bary_weights(U, U[:2562], tris)
    res = {"n_vertices_without_triangle": int(np.sum(T < 0)), "ico4_vertices_weight1": bool(np.allclose(Wt[:2562].max(1), 1))}
    vmax = {m: max(float(Z[f"{m}__{c.replace('|', '__')}__{k}"].max()) for c in cc.CELLS for k in cc.METHODS) for m in ("meg", "eeg")}
    tiles = []
    for mod in ("meg", "eeg"):
        img = np.asarray(Image.open(cc.MO / f"fig2e_proto_{mod}.png").convert("RGB"))
        for i, c in enumerate(cc.CELLS):
            for j, m in enumerate(cc.METHODS):
                r = Z[f"{mod}__{c.replace('|', '__')}__{m}"][:2562]
                lin = np.einsum("ij,ij->i", Wt, r[tris[T]])
                near = r[Hm["nn_ico"]]
                x, y, w, h = (1 + 22 + j * 19.5, 5 + i * 13.5, 19.5, 13.5)
                c0, r0 = int(round(x * cc.PXMM)), int(round(y * cc.PXMM))
                crop = img[r0:r0 + int(round(h * cc.PXMM)), c0:c0 + int(round(w * cc.PXMM))].astype(float) / 255
                sil = ndimage.binary_fill_holes(crop.min(2) < 0.985)
                rr_, cc_ = np.nonzero(sil)
                Vx = Hm["inflated"]
                u, v, d, cam = cc.view_uvd(Vx, "lh", "lateral")
                s = 0.5 * ((cc_.max() - cc_.min() + 1) / (u.max() - u.min()) + (rr_.max() - rr_.min() + 1) / (v.max() - v.min()))
                cols = np.floor(cc_.min() - 0.5 + (u - u.min()) * s).astype(int)
                rows = np.floor(rr_.min() - 0.5 + (v.max() - v) * s).astype(int)
                ok = (rows >= 0) & (rows < sil.shape[0]) & (cols >= 0) & (cols < sil.shape[1])
                zb = cc.splat(rows, cols, d, sil.shape)
                zmin = ndimage.minimum_filter(np.where(np.isfinite(zb), zb, 1e9), size=3)
                vis = np.zeros(len(d), bool)
                vis[ok] = d[ok] <= zmin[rows[ok], cols[ok]] + 1.0
                fac = np.abs(Hm["normals"]["inflated"] @ cam)
                dark = (crop.max(2) < 60 / 255) & ((crop.max(2) - crop.min(2)) < 20 / 255)
                nd = ndimage.binary_dilation(dark, iterations=3)
                sel = np.flatnonzero(vis & ok & (fac > 0.5) & (np.arange(len(d)) >= 2562))
                sel = sel[~nd[rows[sel], cols[sel]]]
                sel = sel[(np.abs(lin[sel] - near[sel]) > 0.1 * vmax[mod]) & (lin[sel] > 0) & (near[sel] > 0)
                          & (np.abs(lin[sel] - 1) > 0.15) & (np.abs(near[sel] - 1) > 0.15)]
                if sel.size < 20:
                    continue
                sul = Hm["sulc"][sel] > 0
                obs = crop[rows[sel], cols[sel]]
                out = {"mod": mod, "cell": c, "method": m, "n": int(sel.size)}
                for tag, val in (("linear", lin[sel]), ("nearest_ico4", near[sel])):
                    idx = np.clip(np.floor(np.clip(val / vmax[mod], 0, 1) * 256).astype(int), 0, 255)
                    C = cc.LUT[idx] * np.where(sul, 0.85, 1.0)[:, None]
                    e = np.clip(C * (0.3 + 0.8 * fac[sel])[:, None], 0, 1)
                    out[f"rgb_maxdiff_median_{tag}"] = float(np.median(np.abs(obs - e).max(1) * 255))
                tiles.append(out)
    res["tiles"] = tiles
    res["n_tiles"] = len(tiles)
    res["linear_better_in_all_tiles"] = bool(all(t["rgb_maxdiff_median_linear"] < t["rgb_maxdiff_median_nearest_ico4"] for t in tiles))
    res["median_over_tiles"] = {k: float(np.median([t[k] for t in tiles])) for k in ("rgb_maxdiff_median_linear", "rgb_maxdiff_median_nearest_ico4")}
    # MEG left/right convention: Vectorview selections vs device x of the site positions
    d1 = np.load(cc.OUT / "chk_fig1d_values.npz")
    stems = [str(s) for s in d1["stems"]]
    pos = d1["pos_grad_site"]
    side = {}
    for sn in ("Left-temporal", "Right-temporal", "Left-frontal", "Right-frontal", "Left-occipital", "Right-occipital"):
        ch = {c.replace(" ", "")[:-1] for c in mne.read_vectorview_selection(sn)}
        ix = [k for k, s in enumerate(stems) if s in ch]
        side[sn] = {"n_sites": len(ix), "mean_x_mm": float(pos[ix, 0].mean()), "mean_y_mm": float(pos[ix, 1].mean())}
    res["vectorview_selection_positions"] = side
    (cc.OUT / "chk_cortex_interp.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "tiles"}, indent=1))


if __name__ == "__main__":
    main()
