#!/usr/bin/env python3
"""CHK-FIG: (1) topology of the stored truth regions on the ico4 mesh (components, enclosed holes, per hemisphere);
(2) how far colours read naively off the lit Fig 2e tiles (nearest colour-bar entry, no lighting correction)
deviate from the true ratio (quantifies the 'lighting shades the colours' caveat).
Writes $V/figures/chk_fig/out/chk_truth_topology.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import chk_cortex as cc

def main():
    import mne
    src = mne.read_source_spaces(cc.R / "analysis/corrected_MEG_anatomical_geometry_v1/fsaverage-ico4-src.fif", verbose=False)
    Z = np.load(cc.OUT / "chk_fig2e_ratios.npz")
    res = {"truth": {}}
    for mod in ("meg", "eeg"):
        for c in ("HG_15|uniform|E2", "STG_15|uniform|E2"):
            tr = Z[f"{mod}__{c.replace('|', '__')}__truth"] > 0.5
            out = {}
            for hi, h in enumerate(("lh", "rh")):
                t = tr[hi * 2562:(hi + 1) * 2562]
                if not t.any():
                    out[h] = {"n_truth": 0}
                    continue
                tri = np.asarray(src[hi]["use_tris"])
                e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
                A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(2562, 2562)).tocsr()
                A = A + A.T
                ncomp, lab = connected_components(A[t][:, t], directed=False)
                sizes = np.bincount(lab)
                nn, labn = connected_components(A[~t][:, ~t], directed=False)
                nsz = np.bincount(labn)
                out[h] = {"n_truth": int(t.sum()), "n_components": int(ncomp), "component_sizes": sorted(sizes.tolist(), reverse=True),
                          "n_enclosed_holes": int(nn - 1), "hole_sizes": sorted(nsz.tolist())[:-1]}
            res["truth"][f"{mod}|{c.split('|')[0]}"] = out
    # naive colour reading of lit tiles (MEG main panel)
    Hm = cc.load_hemi("lh")
    errs = []
    vmax = max(float(Z[f"meg__{c.replace('|', '__')}__{k}"].max()) for c in cc.CELLS for k in cc.METHODS)
    img = np.asarray(Image.open(cc.MO / "fig2e_proto_meg.png").convert("RGB"))
    for i, c in enumerate(cc.CELLS):
        for j, m in enumerate(cc.METHODS):
            r = Z[f"meg__{c.replace('|', '__')}__{m}"][:2562]
            x, y, w, h = (1 + 22 + j * 19.5, 5 + i * 13.5, 19.5, 13.5)
            c0, r0 = int(round(x * cc.PXMM)), int(round(y * cc.PXMM))
            crop = img[r0:r0 + int(round(h * cc.PXMM)), c0:c0 + int(round(w * cc.PXMM))].astype(float) / 255
            sil = ndimage.binary_fill_holes(crop.min(2) < 0.985)
            rr_, cc_ = np.nonzero(sil)
            u, v, d, cam = cc.view_uvd(Hm["inflated"], "lh", "lateral")
            s = 0.5 * ((cc_.max() - cc_.min() + 1) / (u.max() - u.min()) + (rr_.max() - rr_.min() + 1) / (v.max() - v.min()))
            cols = np.floor(cc_.min() - 0.5 + (u - u.min()) * s).astype(int)
            rows = np.floor(rr_.min() - 0.5 + (v.max() - v) * s).astype(int)
            ok = (rows >= 0) & (rows < sil.shape[0]) & (cols >= 0) & (cols < sil.shape[1])
            zb = cc.splat(rows, cols, d, sil.shape)
            zmin = ndimage.minimum_filter(np.where(np.isfinite(zb), zb, 1e9), size=3)
            vis = np.zeros(len(d), bool); vis[ok] = d[ok] <= zmin[rows[ok], cols[ok]] + 1.0
            dark = (crop.max(2) < 60 / 255) & ((crop.max(2) - crop.min(2)) < 20 / 255)
            nd = ndimage.binary_dilation(dark, iterations=3)
            sel = np.flatnonzero(vis[:2562] & ok[:2562] & (r > 0) & (np.abs(r - 1) > 0.15))
            sel = sel[~nd[rows[sel], cols[sel]]]
            obs = crop[rows[sel], cols[sel]]
            idx = np.linalg.norm(obs[:, None, :] - cc.LUT[None], axis=2).argmin(1)
            errs.extend(list(((idx + 0.5) / 256 * vmax - r[sel]) / vmax))
    errs = np.abs(np.array(errs))
    res["naive_colourbar_reading_meg"] = {"n_vertices": int(errs.size), "median_abs_err_frac_of_vmax": float(np.median(errs)),
                                          "p90_abs_err_frac_of_vmax": float(np.percentile(errs, 90)),
                                          "frac_err_gt_10pct_of_vmax": float(np.mean(errs > 0.10)),
                                          "frac_err_gt_20pct_of_vmax": float(np.mean(errs > 0.20))}
    (cc.OUT / "chk_truth_topology.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
