#!/usr/bin/env python3
"""CHK-FIG round 2: colour bars in the composed PDFs. (1) the spec's lookup table equals my LUT (figlib hex stops,
256 entries); (2) the colour-bar image XObject in the PDF equals my LUT laid out low -> high (left -> right for
horizontal bars, bottom -> top for vertical), entry of the value at each pixel centre; (3) placed resolution.
Usage: python3 chk_r2_colorbars.py <exec_out_dir> <spec_dir> <out_json>"""
import json, sys
from pathlib import Path
import fitz
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chk_topo_pixels as tp  # noqa: E402

od, sd, outp = map(Path, sys.argv[1:4])
MY = {"seq": np.round(tp.lut(tp.SEQ)).astype(int), "div": np.round(tp.lut(tp.DIV)).astype(int)}
res = {}
for sp in sorted(sd.glob("*.json")):
    spec = json.loads(sp.read_text())
    doc = fitz.open(od / f"{spec['stem']}.pdf")
    xo = {}
    for x in range(1, doc.xref_length()):
        try:
            if "/Subtype /Image" in doc.xref_object(x, compressed=False):
                p = fitz.Pixmap(doc, x)
                xo[x] = np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, p.n)[:, :, :3].astype(int)
        except Exception:
            pass
    out = []
    for it in spec["items"]:
        if it["type"] != "colorbar":
            continue
        L = np.round(np.asarray(it["lut"], float) * 255).astype(int)
        kind = min(MY, key=lambda k: np.abs(MY[k] - L).max())
        o = {"label": it["label"], "lut_kind": kind, "lut_maxdiff_vs_mine": int(np.abs(MY[kind] - L).max())}
        x, y, w, h = it["rect"]
        hor = it["orient"] == "h"
        cand = []
        for k, a in xo.items():
            n = a.shape[1] if hor else a.shape[0]
            f = (np.arange(n) + 0.5) / n
            idx = np.minimum((f * 256).astype(int), 255)
            exp = MY[kind][idx]
            line = a[a.shape[0] // 2, :, :] if hor else a[::-1][:, a.shape[1] // 2, :]   # stored rows are top-down? test both
            line_flip = a[a.shape[0] // 2, ::-1, :] if hor else a[:, a.shape[1] // 2, :]
            uniform = bool(np.all(a == a[:, :1, :])) if not hor else bool(np.all(a == a[:1, :, :]))
            for tag, ln in (("A", line), ("B", line_flip)):
                if ln.shape == exp.shape and np.array_equal(ln, exp) and (np.all(a == a[:1]) if hor else np.all(a == a[:, :1])):
                    cand.append((k, tag, a.shape[1], a.shape[0]))
        o["matching_xobjects"] = cand
        o["placed_dpi"] = [(cand[0][2] / (w / 25.4)) if cand else None, (cand[0][3] / (h / 25.4)) if cand else None]
        out.append(o)
    res[spec["stem"]] = out
Path(outp).write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, v)
