#!/usr/bin/env python3
"""CHK-FIG round 2 diagnostic (numpy only):
(1) PDF render at the raster pitch (as chk_r2_pdf_embed.py): are the non-identical pixels all close to a vector item
    drawn on top of the raster (markers, outline / iso lines, colour-bar frame)? Mask = raster pixels within
    `tol_mm` of any spec polyline vertex (densified) or marker centre (+ marker radius).
(2) Composed 600-dpi PNG: grid search of a constant sampling offset (du, dv, raster pixels) that maximises the fraction
    of PNG pixels identical to the raster pixel under them, away from vector items. Tells whether the PNG is a plain
    nearest-neighbour resample with a sub-pixel shift.
Usage: python3 chk_r2_png_offset.py <exec_out_dir> <spec_dir> <raster_dir> <out_json>"""
import json
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

PT = 72 / 25.4


def dilate(mask, r):
    """Square dilation by r pixels using cumulative sums."""
    if r <= 0:
        return mask
    m = mask.astype(np.int32)
    c = np.pad(m, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    H, W = mask.shape
    s = c[2 * r + 1:2 * r + 1 + H, 2 * r + 1:2 * r + 1 + W] - c[:H, 2 * r + 1:2 * r + 1 + W] - c[2 * r + 1:2 * r + 1 + H, :W] + c[:H, :W]
    return s > 0


def vector_mask(spec, rect, shape, tol_mm):
    x, y, w, h = rect
    ny, nx = shape
    m = np.zeros(shape, bool)
    pts, rad = [], []
    for it in spec["items"]:
        if it["type"] == "lines":
            for p in it["polylines"]:
                p = np.asarray(p, float).reshape(-1, 2)
                for a, b in zip(p[:-1], p[1:]):
                    n = max(2, int(np.hypot(*(b - a)) / 0.01) + 1)
                    t = np.linspace(0, 1, n)[:, None]
                    pts.append(a + t * (b - a))
                    rad.append(np.full(n, 0.0))
        elif it["type"] == "markers":
            xy = np.asarray(it["xy"], float).reshape(-1, 2)
            pts.append(xy)
            rad.append(np.full(len(xy), float(it["size"]) / PT / 2))
        elif it["type"] == "colorbar":
            cx, cy, cw, chh = it["rect"]
            for a, b in (((cx, cy), (cx + cw, cy)), ((cx + cw, cy), (cx + cw, cy + chh)), ((cx + cw, cy + chh), (cx, cy + chh)), ((cx, cy + chh), (cx, cy))):
                a, b = np.array(a), np.array(b)
                n = max(2, int(np.hypot(*(b - a)) / 0.01) + 1)
                t = np.linspace(0, 1, n)[:, None]
                pts.append(a + t * (b - a))
                rad.append(np.full(n, 0.0))
    if not pts:
        return m
    P = np.vstack(pts)
    Rr = np.concatenate(rad)
    for rr in np.unique(Rr):
        Q = P[Rr == rr]
        c = np.floor((Q[:, 0] - x) / w * nx).astype(int)
        r = np.floor((Q[:, 1] - y) / h * ny).astype(int)
        ok = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
        mm = np.zeros(shape, bool)
        mm[r[ok], c[ok]] = True
        m |= dilate(mm, int(np.ceil((rr + tol_mm) * nx / w)))
    return m


def main():
    od, sd, rd, outp = map(Path, sys.argv[1:5])
    tol = 0.3
    res = {"tol_mm": tol}
    for sp in sorted(sd.glob("*.json")):
        spec = json.loads(sp.read_text())
        stem = spec["stem"]
        page = fitz.open(od / f"{stem}.pdf")[0]
        pimg = np.asarray(Image.open(od / f"{stem}.png").convert("RGB"))
        W, H = float(spec["W_mm"]), float(spec["H_mm"])
        ppm = [pimg.shape[1] / W, pimg.shape[0] / H]
        out = []
        for it in spec["items"]:
            if it["type"] != "image":
                continue
            ras = np.asarray(Image.open(rd / Path(it["file"]).name).convert("RGB"))
            ny, nx = ras.shape[:2]
            x, y, w, h = it["rect"]
            vm = vector_mask(spec, (x, y, w, h), (ny, nx), tol)
            # (1) PDF render at the raster pitch
            zx, zy = nx / (w * PT), ny / (h * PT)
            pm = page.get_pixmap(matrix=fitz.Matrix(zx, 0, 0, zy, -x * PT * zx, -y * PT * zy),
                                 clip=fitz.Rect(x * PT, y * PT, (x + w) * PT, (y + h) * PT), alpha=False)
            r = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3]
            jj, ii = np.meshgrid(np.arange(pm.width), np.arange(pm.height))
            ci, ri = pm.x + jj, pm.y + ii
            ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
            same = np.all(r[ok] == ras[ri[ok], ci[ok]], axis=1)
            nearv = vm[ri[ok], ci[ok]]
            o = {"raster": Path(it["file"]).name, "render_frac_identical_all": float(same.mean()),
                 "render_frac_identical_away_from_vector_items": float(same[~nearv].mean()),
                 "render_n_differing_away_from_vector_items": int((~same & ~nearv).sum()),
                 "frac_pixels_near_vector_items": float(nearv.mean())}
            if (~same & ~nearv).any():
                d = np.abs(r[ok][~same & ~nearv].astype(int) - ras[ri[ok], ci[ok]][~same & ~nearv].astype(int)).max(1)
                o["render_maxdiff_away_from_vector_items"] = int(d.max())
                o["render_median_diff_of_differing_away"] = float(np.median(d))
            # (2) PNG nearest offset search
            c0, c1 = int(np.floor(x * ppm[0])), int(np.ceil((x + w) * ppm[0]))
            r0, r1 = int(np.floor(y * ppm[1])), int(np.ceil((y + h) * ppm[1]))
            cc, rr_ = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
            u0 = ((cc + 0.5) / ppm[0] - x) / w * nx
            v0 = ((rr_ + 0.5) / ppm[1] - y) / h * ny
            best = (-1, 0, 0)
            grid = {}
            for du in np.arange(-1.5, 1.51, 0.25):
                for dv in np.arange(-1.5, 1.51, 0.25):
                    u, v = u0 + du, v0 + dv
                    k = (u >= 0) & (u < nx) & (v >= 0) & (v < ny)
                    ui, vi = np.floor(u[k]).astype(int), np.floor(v[k]).astype(int)
                    keep = ~vm[vi, ui]
                    f = float(np.mean(np.all(pimg[rr_[k], cc[k]][keep] == ras[vi[keep], ui[keep]], axis=1)))
                    grid[f"{du:+.2f},{dv:+.2f}"] = f
                    if f > best[0]:
                        best = (f, float(du), float(dv))
            o["png_nearest_frac_identical_at_zero_offset_away_from_vector"] = grid["+0.00,+0.00"]
            o["png_nearest_best_offset_raster_px"] = [best[1], best[2]]
            o["png_nearest_best_frac_identical_away_from_vector"] = best[0]
            o["png_best_offset_mm"] = [best[1] * w / nx, best[2] * h / ny]
            out.append(o)
        res[stem] = {"items": out,
                     "render_away_identical_min": min(i["render_frac_identical_away_from_vector_items"] for i in out),
                     "render_away_n_differing_total": int(sum(i["render_n_differing_away_from_vector_items"] for i in out)),
                     "png_zero_offset_min": min(i["png_nearest_frac_identical_at_zero_offset_away_from_vector"] for i in out),
                     "png_best_offset_frac_min": min(i["png_nearest_best_frac_identical_away_from_vector"] for i in out),
                     "png_best_offsets_px": sorted({tuple(i["png_nearest_best_offset_raster_px"]) for i in out})}
    Path(outp).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k != "tol_mm":
            print(k, {kk: vv for kk, vv in v.items() if kk != "items"})


if __name__ == "__main__":
    main()
