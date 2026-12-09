#!/usr/bin/env python3
"""CHK-FIG round 2: Fig 2e vector lines (truth outline, ratio = 1 dashed line) in the specs vs my own projection.

For every tile listed in out/fig2e_proto_<mod>.json (rect, hemisphere, view, surface, cell, method):
  * my projection: my view_uvd (chk_cortex.py) of my copy of the fsaverage surface; tile window by the documented rule
    (surface bounding box + 2 mm padding, widened to the tile aspect); my visibility (z-buffer, 0.4 mm cells, 3x3 min,
    tolerance 1 mm); the rendered silhouette bounding box (non-white raster pixels) vs my predicted one (checks the
    window mapping);
  * truth outline (dark lines inside the rect): distance of every line point to my visible boundary of the cell's truth
    (nearest-ico4 labelling, raw stored truth), in surface mm; control = the other site's truth; coverage = fraction of
    my visible boundary vertices of my display-cleaned truth (pieces <= 3 vertices dropped, single-vertex holes filled)
    within 3 mm of a line point;
  * ratio = 1 line (white lines inside the rect): my own linear (barycentric) interpolation of my ratio to the
    full-resolution mesh, iso-crossings on mesh edges, projected, visible ones; distance line point -> my crossings and
    coverage of my visible crossings by line points (surface mm);
  * every line point inside my projected silhouette (nothing drawn off the brain).
Writes $V/figures/chk_fig/out_r2/chk_r2_cortex_lines.json"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import chk_cortex as cc  # noqa: E402
import chk_cortex_interp as ci  # noqa: E402

M = cc.V / "figures/matlab_v4"
OUT2 = cc.V / "figures/chk_fig/out_r2"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def clean(t, tris):
    """my display clean-up on the ico4 mesh: fill single-vertex holes (non-truth components other than the largest),
    drop truth pieces of <= 3 vertices"""
    n = t.size
    A = coo_matrix((np.ones(3 * len(tris)), (tris[:, [0, 1, 2]].ravel(), tris[:, [1, 2, 0]].ravel())), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(int)
    t = t.copy()
    idx = np.flatnonzero(~t)
    if t.any() and idx.size:
        k, lab = connected_components(A[idx][:, idx], directed=False)
        sz = np.bincount(lab)
        big = sz.argmax()
        for c in range(k):
            if c != big and sz[c] == 1:
                t[idx[lab == c]] = True
    idx = np.flatnonzero(t)
    if idx.size:
        k, lab = connected_components(A[idx][:, idx], directed=False)
        sz = np.bincount(lab)
        for c in range(k):
            if sz[c] <= 3:
                t[idx[lab == c]] = False
    return t


def main():
    import mne
    src = mne.read_source_spaces(ci.SRC, verbose=False)
    Z = np.load(cc.OUT / "chk_fig2e_ratios.npz")
    H = {h: cc.load_hemi(h) for h in ("lh", "rh")}
    W = {}
    for k, h in enumerate(("lh", "rh")):
        U = H[h]["sphere"] / np.linalg.norm(H[h]["sphere"], axis=1, keepdims=True)
        tris = np.asarray(src[k]["use_tris"])
        T, Wt = ci.bary_weights(U, U[:2562], tris)
        W[h] = (T, Wt, tris)
    res = {"tiles": []}
    for mod in ("meg", "eeg"):
        J = json.loads((M / f"out/fig2e_proto_{mod}.json").read_text())
        specs = {}
        for t in J["tiles"]:
            fig = t["figure"]
            if fig not in specs:
                specs[fig] = json.loads((M / f"work/spec/{fig}.json").read_text())
            x, y, w, h = t["rect_mm"]
            hemi, view, surf = t["hemi"], t["view"], t["surf"]
            off = 0 if hemi == "lh" else 2562
            key = f"{mod}__{t['cell'].replace('|', '__')}"
            ratio = Z[f"{key}__{t['method']}"][off:off + 2562]
            truth = Z[f"{key}__truth"][off:off + 2562] > 0.5
            other = cc.CELLS[(cc.CELLS.index(t["cell"]) + 2) % 4]
            ctrl = Z[f"{mod}__{other.replace('|', '__')}__truth"][off:off + 2562] > 0.5
            Hm = H[hemi]
            Vx = Hm[surf]
            u, v, d, cam = cc.view_uvd(Vx, hemi, view)
            pad = 2.0
            ub, vb = (u.min(), u.max()), (v.min(), v.max())
            uw, vh = ub[1] - ub[0] + 2 * pad, vb[1] - vb[0] + 2 * pad
            if uw / vh > w / h:
                vh = uw / (w / h)
            else:
                uw = vh * (w / h)
            xl0, yl1 = (ub[0] + ub[1]) / 2 - uw / 2, (vb[0] + vb[1]) / 2 + vh / 2
            s = w / uw                                     # page mm per surface mm
            o = {"figure": fig, "cell": t["cell"], "method": t["method"], "view": f"{hemi} {view} {surf}", "page_mm_per_surface_mm": s}
            # window mapping vs the raster's silhouette
            spec = specs[fig]
            img_it = [it for it in spec["items"] if it["type"] == "image" and abs(it["rect"][0] - x) < 1e-6 and abs(it["rect"][1] - y) < 1e-6][0]
            ras = np.asarray(Image.open(M / "work/rasters" / Path(img_it["file"]).name).convert("RGB")).astype(int)
            nonw = np.argwhere(ras.min(2) < 250)
            pxmm = ras.shape[1] / w
            got = [nonw[:, 1].min() / pxmm, nonw[:, 0].min() / pxmm, (nonw[:, 1].max() + 1) / pxmm, (nonw[:, 0].max() + 1) / pxmm]
            pred = [(ub[0] - xl0) * s, (yl1 - vb[1]) * s, (ub[1] - xl0) * s, (yl1 - vb[0]) * s]
            o["silhouette_bbox_maxdiff_mm"] = float(np.max(np.abs(np.array(got) - np.array(pred))))
            # visibility (z-buffer in surface mm)
            cell = 0.4
            ci_ = np.floor((u - ub[0]) / cell).astype(int)
            ri_ = np.floor((vb[1] - v) / cell).astype(int)
            shp = (ri_.max() + 1, ci_.max() + 1)
            zb = np.full(shp, np.inf)
            np.minimum.at(zb, (ri_, ci_), d)
            zmin = ndimage.minimum_filter(np.where(np.isfinite(zb), zb, 1e9), size=3)
            vis = d <= zmin[ri_, ci_] + 1.0
            sil = ndimage.binary_fill_holes(ndimage.binary_closing(np.isfinite(zb), iterations=2))

            def to_surf(P):
                return np.c_[xl0 + (P[:, 0] - x) / s, yl1 - (P[:, 1] - y) / s]

            def inside_sil(Q):
                c_ = np.floor((Q[:, 0] - ub[0]) / cell).astype(int)
                r_ = np.floor((vb[1] - Q[:, 1]) / cell).astype(int)
                ok = (c_ >= 0) & (c_ < shp[1]) & (r_ >= 0) & (r_ < shp[0])
                out = np.zeros(len(Q), bool)
                out[ok] = ndimage.binary_dilation(sil, iterations=1)[r_[ok], c_[ok]]
                return out
            lines = [it for it in spec["items"] if it["type"] == "lines"]
            mine = []
            for it in lines:
                P = np.vstack([np.asarray(p, float).reshape(-1, 2) for p in it["polylines"]])
                if np.all((P[:, 0] >= x - 1e-3) & (P[:, 0] <= x + w + 1e-3) & (P[:, 1] >= y - 1e-3) & (P[:, 1] <= y + h + 1e-3)):
                    mine.append(it)
            dark = [it for it in mine if max(it["color"]) < 0.3]
            white = [it for it in mine if min(it["color"]) > 0.9]
            o["n_dark_line_items"], o["n_white_line_items"] = len(dark), len(white)
            UV = np.c_[u, v]
            fac = np.abs(Hm["normals"][surf] @ cam)
            if dark:
                P = to_surf(np.vstack([np.asarray(p, float).reshape(-1, 2) for it in dark for p in it["polylines"]]))
                o["truth_line_points_inside_silhouette_frac"] = float(inside_sil(P).mean())
                for tag, tr in (("truth", truth), ("control_other_site", ctrl)):
                    lab = tr[Hm["nn_ico"]]
                    b = cc.boundary(lab, Hm["edges"]) & vis & (fac > 0.2)
                    if b.sum() == 0:
                        o[f"truth_line_vs_{tag}"] = {"n_boundary_visible": 0}
                        continue
                    dd, _ = cKDTree(UV[b]).query(P)
                    o[f"truth_line_vs_{tag}"] = {"n_line_points": int(len(P)), "median_surface_mm": float(np.median(dd)),
                                                 "p95_surface_mm": float(np.percentile(dd, 95)), "frac_within_3mm": float(np.mean(dd <= 3))}
                lab = clean(truth, W[hemi][2])[Hm["nn_ico"]]
                b = cc.boundary(lab, Hm["edges"]) & vis & (fac > 0.2)
                if b.sum():
                    back, _ = cKDTree(P).query(UV[b])
                    o["my_clean_truth_boundary_covered_within_3mm_frac"] = float(np.mean(back <= 3))
                    o["my_clean_truth_boundary_n_visible"] = int(b.sum())
            else:
                lab = clean(truth, W[hemi][2])[Hm["nn_ico"]]
                b = cc.boundary(lab, Hm["edges"]) & vis & (fac > 0.2)
                o["my_clean_truth_boundary_n_visible_without_line"] = int(b.sum())
            # ratio = 1 crossings, my linear interpolation
            T, Wt, tris = W[hemi]
            f = np.einsum("ij,ij->i", Wt, ratio[tris[T]])
            e = Hm["edges"]
            sa, sb = f[e[:, 0]] >= 1, f[e[:, 1]] >= 1
            ce = e[sa != sb]
            tt = (1 - f[ce[:, 0]]) / (f[ce[:, 1]] - f[ce[:, 0]])
            X = Vx[ce[:, 0]] + tt[:, None] * (Vx[ce[:, 1]] - Vx[ce[:, 0]])
            cu, cv, cd, _ = cc.view_uvd(X, hemi, view)
            c_ = np.floor((cu - ub[0]) / cell).astype(int).clip(0, shp[1] - 1)
            r_ = np.floor((vb[1] - cv) / cell).astype(int).clip(0, shp[0] - 1)
            cvis = cd <= zmin[r_, c_] + 1.0
            CUV = np.c_[cu, cv][cvis]
            o["my_iso1_crossings_visible"] = int(cvis.sum())
            if white:
                P = to_surf(np.vstack([np.asarray(p, float).reshape(-1, 2) for it in white for p in it["polylines"]]))
                o["iso1_line_points_inside_silhouette_frac"] = float(inside_sil(P).mean())
                if len(CUV):
                    dd, _ = cKDTree(CUV).query(P)
                    back, _ = cKDTree(P).query(CUV)
                    o["iso1_line_vs_my_crossings"] = {"n_line_points": int(len(P)), "median_surface_mm": float(np.median(dd)),
                                                      "p95_surface_mm": float(np.percentile(dd, 95)), "max_surface_mm": float(dd.max()),
                                                      "my_visible_crossings_within_0.5mm_frac": float(np.mean(back <= 0.5)),
                                                      "my_visible_crossings_within_1mm_frac": float(np.mean(back <= 1.0))}
            res["tiles"].append(o)
    T_ = res["tiles"]

    def agg(key, sub):
        vals = [t[key][sub] for t in T_ if key in t and sub in t[key]]
        return {"n_tiles": len(vals), "min": float(np.min(vals)), "median": float(np.median(vals)), "max": float(np.max(vals))} if vals else None
    res["summary"] = {
        "silhouette_bbox_maxdiff_mm_max": float(max(t["silhouette_bbox_maxdiff_mm"] for t in T_)),
        "truth_line_median_mm": agg("truth_line_vs_truth", "median_surface_mm"),
        "truth_line_within_3mm": agg("truth_line_vs_truth", "frac_within_3mm"),
        "control_line_median_mm": agg("truth_line_vs_control_other_site", "median_surface_mm"),
        "control_line_within_3mm": agg("truth_line_vs_control_other_site", "frac_within_3mm"),
        "iso1_median_mm": agg("iso1_line_vs_my_crossings", "median_surface_mm"),
        "iso1_p95_mm": agg("iso1_line_vs_my_crossings", "p95_surface_mm"),
        "iso1_max_mm": agg("iso1_line_vs_my_crossings", "max_surface_mm"),
        "iso1_coverage_0.5mm": agg("iso1_line_vs_my_crossings", "my_visible_crossings_within_0.5mm_frac"),
        "iso1_coverage_1mm": agg("iso1_line_vs_my_crossings", "my_visible_crossings_within_1mm_frac"),
        "truth_inside_silhouette_min": float(min(t.get("truth_line_points_inside_silhouette_frac", 1) for t in T_)),
        "iso1_inside_silhouette_min": float(min(t.get("iso1_line_points_inside_silhouette_frac", 1) for t in T_)),
        "clean_truth_coverage_3mm": {"min": float(min(t["my_clean_truth_boundary_covered_within_3mm_frac"] for t in T_ if "my_clean_truth_boundary_covered_within_3mm_frac" in t)),
                                     "median": float(np.median([t["my_clean_truth_boundary_covered_within_3mm_frac"] for t in T_ if "my_clean_truth_boundary_covered_within_3mm_frac" in t]))},
        "tiles_with_my_visible_iso1_but_no_white_line": [f"{t['figure']}|{t['cell']}|{t['method']}|{t['view']}:{t['my_iso1_crossings_visible']}" for t in T_ if t["my_iso1_crossings_visible"] > 0 and t["n_white_line_items"] == 0],
        "tiles_with_white_line_but_no_my_visible_iso1": [f"{t['figure']}|{t['cell']}|{t['method']}|{t['view']}" for t in T_ if t["my_iso1_crossings_visible"] == 0 and t["n_white_line_items"] > 0],
        "tiles_with_my_visible_truth_but_no_dark_line": [f"{t['figure']}|{t['cell']}|{t['method']}|{t['view']}:{t['my_clean_truth_boundary_n_visible_without_line']}" for t in T_ if t.get("my_clean_truth_boundary_n_visible_without_line", 0) > 0],
        "n_tiles": len(T_)}
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": md5(code), "ratios_md5": md5(cc.OUT / "chk_fig2e_ratios.npz")}
    OUT2.mkdir(exist_ok=True)
    (OUT2 / "chk_r2_cortex_lines.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["summary"], indent=1, default=str))


if __name__ == "__main__":
    main()
