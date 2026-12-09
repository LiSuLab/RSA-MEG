#!/usr/bin/env python3
"""CHK-FIG: list every image XObject in each prototype PDF (also those reached only through tiling
patterns, which page.get_images() does not report): filter (DCTDecode = JPEG, FlateDecode = lossless),
pixel size, and the pattern Matrix scale (pt per image pixel) -> effective dpi = 72 / scale.
Usage: python3 chk_pdf_xobj.py <fig_out_dir> <out_json>
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import fitz


def main():
    d, outp = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for f in sorted(d.glob("*.pdf")):
        doc = fitz.open(f)
        imgs, pats = [], []
        for x in range(1, doc.xref_length()):
            try:
                obj = doc.xref_object(x, compressed=False)
            except Exception:
                continue
            if "/Subtype /Image" in obj:
                filt = re.findall(r"/Filter\s*(\[[^\]]*\]|/\w+)", obj)
                w = re.search(r"/Width\s+(\d+)", obj)
                h = re.search(r"/Height\s+(\d+)", obj)
                imgs.append({"xref": x, "filter": filt[0] if filt else None,
                             "w": int(w.group(1)) if w else None, "h": int(h.group(1)) if h else None})
            if "/PatternType 1" in obj:
                m = re.search(r"/Matrix\s*\[\s*([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)", obj)
                if m:
                    a, b, c, dd = (float(v) for v in m.groups())
                    sx = (a * a + b * b) ** 0.5
                    pats.append({"xref": x, "matrix_scale_pt_per_unit": round(sx, 4),
                                 "dpi_if_unit_is_pixel": round(72 / sx, 1) if sx else None})
        filters = sorted({str(i["filter"]) for i in imgs})
        res[f.name] = {"md5": hashlib.md5(f.read_bytes()).hexdigest(), "n_image_xobjects": len(imgs),
                       "filters": filters,
                       "n_dct_jpeg": sum("DCTDecode" in str(i["filter"]) for i in imgs),
                       "image_px_sizes": sorted({(i["w"], i["h"]) for i in imgs}, key=lambda t: -(t[0] or 0) * (t[1] or 0))[:12],
                       "n_tiling_patterns": len(pats),
                       "pattern_matrix_scales": sorted({p["matrix_scale_pt_per_unit"] for p in pats}),
                       "pattern_dpi_if_unit_is_pixel": sorted({p["dpi_if_unit_is_pixel"] for p in pats})}
    outp.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v["n_image_xobjects"], v["filters"], v["n_dct_jpeg"], v["image_px_sizes"][:4],
              v["n_tiling_patterns"], v["pattern_matrix_scales"], v["pattern_dpi_if_unit_is_pixel"])


if __name__ == "__main__":
    main()
