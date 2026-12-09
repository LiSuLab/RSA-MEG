#!/usr/bin/env python3
"""CHK-FIG: publication checks of the prototype PDFs with PyMuPDF (local copies, md5 recorded).
Page size (mm), fonts (embedded? type), text spans (font, size), raster images (pixel size, placed size, effective dpi),
stroke widths. Usage: python3 chk_pdf.py <fig_out_dir> <out_json>
"""
import hashlib
import json
import sys
from pathlib import Path

import fitz

PT2MM = 25.4 / 72


def main():
    d, outp = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for f in sorted(d.glob("*.pdf")):
        doc = fitz.open(f)
        pg = doc[0]
        r = {"md5": hashlib.md5(f.read_bytes()).hexdigest(), "n_pages": doc.page_count,
             "size_mm": [round(pg.rect.width * PT2MM, 2), round(pg.rect.height * PT2MM, 2)]}
        fonts = []
        for x in pg.get_fonts(full=True):
            xref, ext, ftype, base, name, enc = x[:6]
            emb = False
            try:
                fb = doc.extract_font(xref)
                emb = bool(fb and len(fb) > 3 and fb[3])
            except Exception:
                pass
            fonts.append({"base": base, "type": ftype, "ext": ext, "embedded": emb})
        r["fonts"] = fonts
        sizes, fnames, texts = [], set(), []
        for b in pg.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l["spans"]:
                    if s["text"].strip():
                        sizes.append(round(s["size"], 2))
                        fnames.add(s["font"])
                        texts.append([s["text"], round(s["size"], 2), s["font"]])
        r["text_spans"] = len(texts)
        r["font_sizes_pt"] = sorted(set(sizes))
        r["min_font_pt"] = min(sizes) if sizes else None
        r["span_fonts"] = sorted(fnames)
        r["texts"] = texts
        imgs = []
        for im in pg.get_images(full=True):
            xref, w, h = im[0], im[2], im[3]
            for rect in pg.get_image_rects(xref):
                imgs.append({"px": [w, h], "placed_mm": [round(rect.width * PT2MM, 2), round(rect.height * PT2MM, 2)],
                             "dpi": [round(w / (rect.width / 72), 1), round(h / (rect.height / 72), 1)]})
        r["n_images"] = len(imgs)
        r["image_dpi_min"] = min(min(i["dpi"]) for i in imgs) if imgs else None
        r["images_sample"] = imgs[:3]
        widths = [round(p["width"], 3) for p in pg.get_drawings() if p.get("width")]
        r["stroke_widths_pt"] = sorted(set(widths))
        r["n_vector_paths"] = len(pg.get_drawings())
        res[f.name] = r
    Path(outp).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, r in res.items():
        print(k, r["size_mm"], "fonts:", [(x["base"], x["type"], x["embedded"]) for x in r["fonts"]], "sizes:", r["font_sizes_pt"],
              "imgs:", r["n_images"], "dpi_min:", r["image_dpi_min"], "strokes:", r["stroke_widths_pt"][:6])


if __name__ == "__main__":
    main()
