#!/usr/bin/env python3
"""fig3a_contrast_v4.py (EXEC-FIG, stage 1, lead ruling on deviation f): contrast of the two-tone patch-union outline
of Fig3a against every shade under it.
For every white under-stroke item of $F/maps/Fig3a/spec.json (the patch-union outlines, tiles 1-4), the polylines are
sampled every <= 0.25 raster px; every raster pixel whose centre lies within the under-stroke half-width (0.5 pt) of a
sample is an underlying shade (the rasters carry no outlines). Per pixel: dE_white and dE_ink = OKLab distance x 100 to
#ffffff and to #191919; best = max of the two. Reported: minima over all pixels of best, dE_white and dE_ink, per tile
and, on the grey tiles 2-4, per anatomy class (sulcal / gyral, from the sign of lh.sulc at the front-most vertex under
the pixel). Target (lead): best >= 15 at every point.
Usage: fig3a_contrast_v4.py <out.json>"""
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
F = R / "revision_20261204_v3/figures/v4"
SURF = R / "subjects/fsaverage/surf"
PT_MM = 25.4 / 72


def oklab(rgb):
    c = np.asarray(rgb, float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(lin @ M1.T) @ M2.T


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    pkg = F / "maps/Fig3a"
    spec = json.loads((pkg / "spec.json").read_text())
    vals = json.loads((pkg / "values.json").read_text())
    tiles = vals["tiles"]
    vi, _ = nib.freesurfer.read_geometry(str(SURF / "lh.inflated"))
    sulc = nib.freesurfer.read_morph_data(str(SURF / "lh.sulc"))
    u, v, d = -vi[:, 1], vi[:, 2], vi[:, 0]            # lh lateral: camera at -x, screen right = posterior
    W_ok, K_ok = oklab([1, 1, 1]), oklab(np.array([0x19] * 3) / 255)
    res = {"tiles": {}, "rule": __doc__.split("\n")[1:9]}
    unders = [it for it in spec["items"] if it["type"] == "lines" and np.allclose(it["color"], [1, 1, 1])]
    allbest, allw, allk = [], [], []
    for it in unders:
        P0 = np.vstack([np.asarray(p, float).reshape(-1, 2) for p in it["polylines"]])
        mx, my = np.median(P0, 0)
        tr = [t for t in tiles if t["rect_mm"][0] <= mx <= t["rect_mm"][0] + t["rect_mm"][2]
              and t["rect_mm"][1] <= my <= t["rect_mm"][1] + t["rect_mm"][3]]
        if not tr:
            continue                                     # the key line (on white paper)
        tr = tr[0]
        x0, y0, w, h = tr["rect_mm"]
        img = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(pkg / tr["file"]).convert("RGB")).astype(float) / 255
        Hp, Wp = img.shape[:2]
        sx, sy = Wp / w, Hp / h
        rad = 0.5 * float(it["lw"]) * PT_MM * sx          # half-width of the under-stroke in px
        samp = []
        for p in it["polylines"]:
            p = np.asarray(p, float).reshape(-1, 2)
            q = np.c_[(p[:, 0] - x0) * sx, (p[:, 1] - y0) * sy]
            for a, b in zip(q[:-1], q[1:]):
                n = max(2, int(np.ceil(np.hypot(*(b - a)) / 0.25)) + 1)
                samp.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
        S = np.vstack(samp)
        cc, rr = np.meshgrid(np.arange(Wp) + 0.5, np.arange(Hp) + 0.5)
        lo = np.floor(S.min(0) - rad - 1).astype(int)
        hi = np.ceil(S.max(0) + rad + 1).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [Wp, Hp])
        sub = np.c_[cc[lo[1]:hi[1], lo[0]:hi[0]].ravel(), rr[lo[1]:hi[1], lo[0]:hi[0]].ravel()]
        near = cKDTree(S).query(sub, distance_upper_bound=rad)[0] <= rad
        pix = sub[near]
        col = img[(pix[:, 1] - 0.5).astype(int), (pix[:, 0] - 0.5).astype(int)]
        lab = oklab(col)
        dw = np.linalg.norm(lab - W_ok, axis=1) * 100
        dk = np.linalg.norm(lab - K_ok, axis=1) * 100
        best = np.maximum(dw, dk)
        # anatomy class: front-most vertex among the 8 nearest in screen space
        xl, yl = tr["xlim"], tr["ylim"]
        bu = xl[0] + pix[:, 0] / Wp * (xl[1] - xl[0])
        bv = yl[1] - pix[:, 1] / Hp * (yl[1] - yl[0])
        _, nn = cKDTree(np.c_[u, v]).query(np.c_[bu, bv], k=8)
        front = nn[np.arange(len(nn)), np.argmin(d[nn], 1)]
        sulcal = sulc[front] > 0
        rec = {"tile": tr["name"], "n_pixels": int(len(pix)), "n_samples": int(len(S)), "under_lw_pt": it["lw"],
               "min_best": float(best.min()), "min_dE_white": float(dw.min()), "min_dE_ink": float(dk.min()),
               "share_best_ge_15": float(np.mean(best >= 15))}
        if tr["name"] != "ratio_db":
            for nm, m in (("sulcal", sulcal), ("gyral", ~sulcal)):
                if m.any():
                    rec[nm] = {"n_pixels": int(m.sum()), "min_best": float(best[m].min()), "min_dE_white": float(dw[m].min()),
                               "min_dE_ink": float(dk[m].min()), "shade_range_255": [float(col[m].min() * 255), float(col[m].max() * 255)]}
        res["tiles"].setdefault(tr["name"], []).append(rec)
        allbest.append(best); allw.append(dw); allk.append(dk)
        print(tr["name"], round(rec["min_best"], 1), round(rec["min_dE_white"], 1), round(rec["min_dE_ink"], 1),
              {k: round(rec[k]["min_best"], 1) for k in ("sulcal", "gyral") if k in rec})
    ab = np.concatenate(allbest)
    res["n_outlines"] = len(allbest)
    res["min_best_all"] = float(ab.min())
    res["pass_ge_15"] = bool(ab.min() >= 15)
    res["provenance"] = {"script": str(Path(__file__).resolve()), "script_md5": md5(__file__),
                         "spec_md5": md5(pkg / "spec.json"), "values_md5": md5(pkg / "values.json"), "start_utc": t0}
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
    print("min best", res["min_best_all"], "pass", res["pass_ge_15"], "outlines", res["n_outlines"])


if __name__ == "__main__":
    main()
