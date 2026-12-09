#!/usr/bin/env python3
"""CHK-FIG round 2: are the MATLAB rasters embedded unchanged, at the right place and the right way up, in the
matplotlib-composed PDFs and PNGs? Independent of EXEC-FIG's chk_pdf_images_v2.py (no use of its flip logic).

For every image item in each spec (work/spec/<stem>.json: raster file, rect in mm on the page):
  (a) XObject level: the image XObject whose decoded pixels equal the raster (as stored, or flipped up-down) -
      filter, /Interpolate, SMask, bits;
  (b) displayed result: MuPDF renders the page region of the rect at exactly the raster's pixel pitch (a matrix
      that maps the rect's top-left corner to device (0, 0)); each rendered pixel centre is mapped to the raster
      pixel under it; fraction of pixels identical to the raster, and the same with the raster flipped UD / LR;
  (c) composed 600-dpi PNG: each PNG pixel centre mapped to the raster pixel under it (nearest), fraction identical
      (identity, UD, LR). Pixels covered by vector items (markers, outlines) differ by design; reported as fractions.
Usage: python3 chk_r2_pdf_embed.py <exec_out_dir> <spec_dir> <raster_dir> <out_json>
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

PT = 72 / 25.4


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def frac_equal(a, b):
    return float(np.mean(np.all(a == b, axis=2)))


def main():
    od, sd, rd, outp = map(Path, sys.argv[1:5])
    res = {}
    for sp in sorted(sd.glob("*.json")):
        spec = json.loads(sp.read_text())
        stem = spec["stem"]
        pdf, png = od / f"{stem}.pdf", od / f"{stem}.png"
        doc = fitz.open(pdf)
        page = doc[0]
        W, H = float(spec["W_mm"]), float(spec["H_mm"])
        page_mm = [page.rect.width / PT, page.rect.height / PT]
        pimg = np.asarray(Image.open(png).convert("RGB"))
        ppm = [pimg.shape[1] / W, pimg.shape[0] / H]
        # decoded XObjects
        xobjs = []
        for x in range(1, doc.xref_length()):
            try:
                obj = doc.xref_object(x, compressed=False)
            except Exception:
                continue
            if "/Subtype /Image" in obj:
                pix = fitz.Pixmap(doc, x)
                a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
                filt = re.findall(r"/Filter\s*(\[[^\]]*\]|/\w+)", obj)
                xobjs.append({"xref": x, "arr": a, "filter": filt[0] if filt else None,
                              "interpolate": re.findall(r"/Interpolate\s*(\w+)", obj), "smask": "/SMask" in obj,
                              "bpc": re.findall(r"/BitsPerComponent\s*(\d+)", obj)})
        items = []
        for it in spec["items"]:
            if it["type"] != "image":
                continue
            rf = rd / Path(it["file"]).name
            ras = np.asarray(Image.open(rf).convert("RGB"))
            x, y, w, h = it["rect"]
            nx, ny = ras.shape[1], ras.shape[0]
            o = {"raster": rf.name, "raster_md5": md5(rf), "spec_md5": it["md5"], "px": [nx, ny],
                 "dpi": [nx / (w / 25.4), ny / (h / 25.4)], "rect_mm": [x, y, w, h]}
            # (a) XObject identity
            m = [(q["xref"], "as_stored") for q in xobjs if q["arr"].shape == ras.shape and np.array_equal(q["arr"], ras)]
            m += [(q["xref"], "stored_flipped_ud") for q in xobjs if q["arr"].shape == ras.shape and np.array_equal(q["arr"][::-1], ras)]
            o["xobject_match"] = m
            if m:
                q = [q for q in xobjs if q["xref"] == m[0][0]][0]
                o["xobject_filter"], o["xobject_interpolate"], o["xobject_smask"], o["xobject_bpc"] = q["filter"], q["interpolate"], q["smask"], q["bpc"]
            # (b) MuPDF render at the raster pitch
            zx, zy = nx / (w * PT), ny / (h * PT)
            M = fitz.Matrix(zx, 0, 0, zy, -x * PT * zx, -y * PT * zy)
            pm = page.get_pixmap(matrix=M, clip=fitz.Rect(x * PT, y * PT, (x + w) * PT, (y + h) * PT), alpha=False)
            r = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3]
            ix0, iy0 = pm.x, pm.y
            jj, ii = np.meshgrid(np.arange(pm.width), np.arange(pm.height))
            ci = np.floor(ix0 + jj + 0.5).astype(int)
            ri = np.floor(iy0 + ii + 0.5).astype(int)
            ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
            rr = r[ok][:, None, :]
            o["render_irect"] = [pm.x, pm.y, pm.width, pm.height]
            o["render_frac_identical"] = {
                "identity": frac_equal(rr, ras[ri[ok], ci[ok]][:, None, :]),
                "flip_ud": frac_equal(rr, ras[::-1][ri[ok], ci[ok]][:, None, :]),
                "flip_lr": frac_equal(rr, ras[:, ::-1][ri[ok], ci[ok]][:, None, :])}
            # (c) composed PNG, nearest mapping of pixel centres
            c0, c1 = int(np.floor(x * ppm[0])), int(np.ceil((x + w) * ppm[0]))
            r0, r1 = int(np.floor(y * ppm[1])), int(np.ceil((y + h) * ppm[1]))
            cc, rr_ = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
            u = ((cc + 0.5) / ppm[0] - x) / w * nx
            v = ((rr_ + 0.5) / ppm[1] - y) / h * ny
            ok = (u >= 0) & (u < nx) & (v >= 0) & (v < ny)
            ui, vi = np.floor(u[ok]).astype(int), np.floor(v[ok]).astype(int)
            pp = pimg[rr_[ok], cc[ok]][:, None, :]
            o["png_frac_identical_nearest"] = {
                "identity": frac_equal(pp, ras[vi, ui][:, None, :]),
                "flip_ud": frac_equal(pp, ras[::-1][vi, ui][:, None, :]),
                "flip_lr": frac_equal(pp, ras[:, ::-1][vi, ui][:, None, :])}
            items.append(o)
        res[stem] = {"pdf_md5": md5(pdf), "png_md5": md5(png), "page_mm": page_mm, "spec_page_mm": [W, H],
                     "png_px_per_mm": ppm, "n_image_xobjects": len(xobjs), "n_raster_items": len(items),
                     "all_rasters_matched_to_an_xobject": all(len(i["xobject_match"]) > 0 for i in items),
                     "xobject_filters": sorted({str(q["filter"]) for q in xobjs}),
                     "min_raster_dpi": min(min(i["dpi"]) for i in items),
                     "render_identity_frac_min": min(i["render_frac_identical"]["identity"] for i in items),
                     "render_best_flip_frac_max": max(max(i["render_frac_identical"]["flip_ud"], i["render_frac_identical"]["flip_lr"]) for i in items),
                     "png_identity_frac_min": min(i["png_frac_identical_nearest"]["identity"] for i in items),
                     "png_best_flip_frac_max": max(max(i["png_frac_identical_nearest"]["flip_ud"], i["png_frac_identical_nearest"]["flip_lr"]) for i in items),
                     "items": items}
    Path(outp).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "items"})


if __name__ == "__main__":
    main()
