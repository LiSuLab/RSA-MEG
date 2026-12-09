#!/usr/bin/env python3
"""test_draw_spec_pdf.py (EXEC-FIG, stage 1): PDF half of the draw_spec tests (MAP_SPEC_V4 section 5), PyMuPDF.

Input: a local copy of the test folder written by test_draw_spec.py (test_draw_spec.json, the PDFs, the packages).
  T2  every image placement of the host PDF decodes to its raster PNG pixel for pixel (orientation from the placement
      matrix); colour bars to the lookup-table image (pixel centre rule); placement count = images + colour bars
      (matplotlib writes identical images once; the count of distinct XObjects is reported)
  T3  image placement rectangles = spec rect + offset; text origins (font, size, glyph string) and vector paths (every
      vertex, path by path; marker form origins) of the host minus the offset = those of the standalone page; the
      spec 'lines'/'polygon' vertices are path vertices of both pages (max |d|, mm). Geometry from pdf_exact.py:
      the content-stream decimals in double precision (PyMuPDF's own geometry is single precision).
  T4  600-dpi render of the host, cropped at the pixel-aligned bbox (offset A), vs the standalone render. Raster
      regions away from vector strokes: 0 differing pixels required. Pixels under the anti-aliased footprint of
      vector strokes drawn over a raster (footprint = the page's paths redrawn at their width + 0.3 pt, dilated by
      2 px) are counted and reported with their largest channel difference, as is the anti-aliasing-off count.
  T5  600-dpi render: host + panel vs host only, differing pixels outside the panel bbox
  T7  fonts ArialMT / Arial-BoldMT embedded (TrueType); every spec text extracts exactly; dash arrays = spec (pt)
  T9  polygon vertices at the spec positions; extend-triangle fills = lookup-table end colours; swatch fill = spec grey
      (content-stream colour operands, |d| <= 1e-9)
Usage (CLT Python 3.9 with PyMuPDF): test_draw_spec_pdf.py <local test folder> <remote test folder> [<remote prefix>=<local folder> ...]
"""
import hashlib
import json
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdf_exact import Grid, is_page_background, read_page  # noqa: E402

PT = 25.4 / 72


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


MAPS = []   # (remote prefix, local folder) pairs from argv[3:]


def loc(p, base, rprefix):
    p = str(p)
    for rp, lb in [(rprefix, base)] + MAPS:
        if p.startswith(rp):
            return lb / Path(p[len(rp):].lstrip("/"))
    return Path(p)


def lut_image(it, nx, ny):
    lut = np.asarray(it["lut"], float)
    n = len(lut)
    if it["orient"] == "h":
        f = (np.arange(nx) + 0.5) / nx
        idx = np.minimum((f * n).astype(int), n - 1)
        img = np.repeat(lut[idx][None], ny, 0)
    else:
        f = (np.arange(ny) + 0.5) / ny
        idx = np.minimum((f * n).astype(int), n - 1)[::-1]
        img = np.repeat(lut[idx][:, None], nx, 1)
    return np.round(img * 255).astype(np.uint8)


def xobjects(doc, placements):
    """One entry per image placement of the content stream (pdf_exact), decoded from its own XObject. (PyMuPDF's
    get_image_info attributes identical images to one xref, so it is used for nothing here.)"""
    out = []
    for im in placements:
        xref = im["xref"]
        pix = fitz.Pixmap(doc, xref)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
        if pix.n < 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
        filt = doc.xref_get_key(xref, "Filter")[1]
        out.append({"xref": xref, "name": im["name"], "arr": arr, "filter": filt, "w": pix.width, "h": pix.height,
                    "ctm": im["ctm"], "bbox_mm": im["bbox_mm"]})
    return out


def spans(page):
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln["spans"]:
                txt = "".join(c["c"] for c in sp["chars"])
                if txt.strip():
                    out.append((txt, sp["origin"][0] * PT, sp["origin"][1] * PT, sp["font"], sp["size"]))
    return out


def render(doc, dpi=600):
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]


TOL_MM = 1e-6
TOL_COLOUR = 1e-9


def footprint(page, dpi=600, pad_pt=0.3, dilate_px=2):
    """Pixels covered by the page's vector paths (redrawn black at their width + pad), dilated; the page background
    and full-page fills are skipped."""
    doc2 = fitz.open()
    np2 = doc2.new_page(width=page.rect.width, height=page.rect.height)
    sh = np2.new_shape()
    for dr in page.get_drawings():
        if dr["rect"].width >= page.rect.width * 0.9 and dr["rect"].height >= page.rect.height * 0.9:
            continue
        for it in dr["items"]:
            if it[0] == "l":
                sh.draw_line(it[1], it[2])
            elif it[0] == "c":
                sh.draw_bezier(it[1], it[2], it[3], it[4])
            elif it[0] == "re":
                sh.draw_rect(it[1])
            elif it[0] == "qu":
                sh.draw_quad(it[1])
        sh.finish(color=(0, 0, 0), fill=(0, 0, 0) if dr.get("fill") is not None else None,
                  width=max(dr.get("width") or 0.0, 0.5) + pad_pt)
    sh.commit()
    pix = np2.get_pixmap(dpi=dpi, alpha=False)
    f = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].min(2) < 255
    for _ in range(dilate_px):
        g = f.copy()
        g[1:] |= f[:-1]
        g[:-1] |= f[1:]
        g[:, 1:] |= f[:, :-1]
        g[:, :-1] |= f[:, 1:]
        f = g
    return f


def match_paths(std_paths, host_paths, off):
    """For each standalone path: the host path with the same operators whose vertices minus the offset are closest
    (max |d| over its vertices). Returns the max over standalone paths and the number without any candidate."""
    idx = {}
    for hp in host_paths:
        idx.setdefault((tuple(hp["ops"]), hp["paint"]), []).append(np.asarray(hp["pts"], float) - off)
    worst, unmatched = 0.0, 0
    for sp in std_paths:
        P = np.asarray(sp["pts"], float)
        best = np.inf
        for Q in idx.get((tuple(sp["ops"]), sp["paint"]), []):
            if np.max(np.abs(Q[0] - P[0])) > 1e-3:
                continue
            best = min(best, float(np.max(np.abs(Q - P))))
        if not np.isfinite(best):
            unmatched += 1
        worst = max(worst, best)
    return worst, unmatched


def main():
    base = Path(sys.argv[1])
    rpre = sys.argv[2]
    for a in sys.argv[3:]:
        rp, lb = a.split("=", 1)
        MAPS.append((rp, Path(lb)))
    T = json.loads((base / "test_draw_spec.json").read_text())
    res = {"input_md5": md5(base / "test_draw_spec.json"), "module_md5": T["module_md5"], "tol_mm": TOL_MM,
           "tol_colour": TOL_COLOUR, "packages": {}}
    host_only = fitz.open(loc(T["host_only_pdf"], base, rpre))
    ref_host = render(host_only)
    for pid, r in T["packages"].items():
        sp_path = loc(r["spec"], base, rpre)
        S = json.loads(sp_path.read_text())
        pk = sp_path.parent
        out = {}
        std = fitz.open(loc(r["standalone"]["pdf"], base, rpre))
        SX = read_page(std, page_mm=(S["W_mm"], S["H_mm"]))
        std_paths = [p for p in SX["paths"] if not is_page_background(p, SX["page_mm"])]
        imgs = [it for it in S["items"] if it["type"] == "image"]
        cbs = [it for it in S["items"] if it["type"] == "colorbar"]
        polys = [it for it in S["items"] if it["type"] == "polygon"]
        lines = [it for it in S["items"] if it["type"] == "lines"]
        pv = np.concatenate([np.asarray(it["xy"], float) for it in polys]) if polys else np.zeros((0, 2))
        lv = np.concatenate([np.asarray(p, float).reshape(-1, 2) for it in lines for p in it["polylines"]]) if lines else np.zeros((0, 2))
        gs = Grid([q for p in std_paths for q in p["pts"]])
        out["T3_standalone"] = {"polygon_vertex_max_abs_mm": max([gs.dist(x, y) for x, y in pv], default=0.0),
                                "lines_vertex_max_abs_mm": max([gs.dist(x, y) for x, y in lv], default=0.0),
                                "n_line_vertices": int(len(lv)), "n_polygon_vertices": int(len(pv))}
        out["T3_standalone"]["pass"] = max(out["T3_standalone"]["polygon_vertex_max_abs_mm"],
                                           out["T3_standalone"]["lines_vertex_max_abs_mm"]) <= TOL_MM
        for tag, (x0, y0) in T["offsets_mm"].items():
            off = np.array([x0, y0])
            doc = fitz.open(loc(r[f"host_{tag}"]["pdf"], base, rpre))
            page = doc[0]
            HX = read_page(doc, page_mm=T["host_mm"])
            xo = xobjects(doc, HX["images"])
            # the host's own figure has no images; every image placement belongs to the panel
            t2 = {"n_placements": len(xo), "n_expected": len(imgs) + len(cbs), "n_distinct_xobjects": len({x["xref"] for x in xo}),
                  "dct": sum("DCT" in (x["filter"] or "") for x in xo)}
            used = set()
            per = []
            def pdist(k, rect):
                bb = xo[k]["bbox_mm"]
                return float(np.max(np.abs(np.asarray(bb) - np.asarray([x0 + rect[0], y0 + rect[1], x0 + rect[0] + rect[2], y0 + rect[1] + rect[3]]))))

            for it in imgs:
                png = np.asarray(Image.open(pk / it["file"]).convert("RGB"))
                hits = []
                for k, x in enumerate(xo):
                    if k in used or x["arr"].shape != png.shape:
                        continue
                    a = x["arr"]
                    up = x["ctm"][3] > 0
                    same = np.array_equal(a, png)
                    flip = np.array_equal(a[::-1], png)
                    if (same and up) or (flip and not up):
                        hits.append((k, same, flip))
                # identical content may occur more than once: take the XObject placed nearest the spec rect
                hit = min(hits, key=lambda h: pdist(h[0], it["rect"])) if hits else None
                if hit is None:
                    per.append({"name": it["name"], "identical": False})
                    continue
                used.add(hit[0])
                bb = xo[hit[0]]["bbox_mm"]
                exp = [x0 + it["rect"][0], y0 + it["rect"][1], x0 + it["rect"][0] + it["rect"][2], y0 + it["rect"][1] + it["rect"][3]]
                per.append({"name": it["name"], "identical": True, "stored_flipped": bool(hit[2] and not hit[1]),
                            "placement_max_abs_mm": float(np.max(np.abs(np.asarray(bb) - np.asarray(exp))))})
            for it in cbs:
                hits = []
                for k, x in enumerate(xo):
                    if k in used:
                        continue
                    ref = lut_image(it, x["w"], x["h"])
                    up = x["ctm"][3] > 0
                    if (np.array_equal(x["arr"], ref) and up) or (np.array_equal(x["arr"][::-1], ref) and not up):
                        hits.append(k)
                hit = min(hits, key=lambda k: pdist(k, it["rect"])) if hits else None
                if hit is None:
                    per.append({"name": it.get("name", "colorbar"), "identical": False})
                    continue
                used.add(hit)
                bb = xo[hit]["bbox_mm"]
                x, y, w, h = it["rect"]
                exp = [x0 + x, y0 + y, x0 + x + w, y0 + y + h]
                dpi = min(xo[hit]["w"] / (w / 25.4), xo[hit]["h"] / (h / 25.4))
                per.append({"name": it.get("name", "colorbar"), "identical": True, "dpi_min": dpi,
                            "placement_max_abs_mm": float(np.max(np.abs(np.asarray(bb) - np.asarray(exp))))})
            t2["items"] = per
            t2["pass"] = (t2["n_placements"] == t2["n_expected"] and t2["dct"] == 0
                          and all(p["identical"] for p in per))
            out[f"T2_{tag}"] = t2
            # T3: placement, text origins, paths, marker origins vs standalone + offset (double precision)
            dt = []
            for t in SX["texts"]:
                m = [h for h in HX["texts"] if (h["raw"], h["font"], h["size"], h["dir"]) == (t["raw"], t["font"], t["size"], t["dir"])]
                dt.append(min([max(abs(h["origin"][0] - x0 - t["origin"][0]), abs(h["origin"][1] - y0 - t["origin"][1])) for h in m],
                              default=float("inf")))
            host_paths = [p for p in HX["paths"] if not is_page_background(p, HX["page_mm"])]
            dv, n_unm = match_paths(std_paths, host_paths, off)
            gf = Grid([h["origin"] for h in HX["forms"]]) if HX["forms"] else None
            df = max([gf.dist(f["origin"][0] + x0, f["origin"][1] + y0) for f in SX["forms"]], default=0.0) if gf else \
                (0.0 if not SX["forms"] else float("inf"))
            gh = Grid([q for p in host_paths for q in p["pts"]])
            dpv = max([gh.dist(x + x0, y + y0) for x, y in pv], default=0.0)
            dlv = max([gh.dist(x + x0, y + y0) for x, y in lv], default=0.0)
            t3 = {"image_placement_max_abs_mm": max([p.get("placement_max_abs_mm", np.inf) for p in per], default=0.0),
                  "text_origin_max_abs_mm": max(dt) if dt else 0.0, "n_texts": len(dt),
                  "path_vertex_max_abs_mm": dv, "n_paths": len(std_paths), "n_paths_unmatched": n_unm,
                  "n_path_vertices": int(sum(len(p["pts"]) for p in std_paths)),
                  "marker_origin_max_abs_mm": df, "n_markers": len(SX["forms"]),
                  "spec_polygon_vertex_max_abs_mm": dpv, "spec_lines_vertex_max_abs_mm": dlv}
            t3["max_abs_mm"] = max(t3["image_placement_max_abs_mm"], t3["text_origin_max_abs_mm"], dv, df, dpv, dlv)
            t3["reported_mm"] = f"{t3['max_abs_mm']:.6f}"
            t3["pass"] = t3["max_abs_mm"] <= TOL_MM and n_unm == 0
            out[f"T3_{tag}"] = t3
            if tag == "A":
                rh = render(doc)
                rs = render(std)
                c0, r0 = int(round(x0 / 25.4 * 600)), int(round(y0 / 25.4 * 600))
                crop = rh[r0:r0 + rs.shape[0], c0:c0 + rs.shape[1]]
                dmax = np.abs(crop.astype(int) - rs.astype(int)).max(2)
                diff = dmax > 0
                rmask = np.zeros(diff.shape, bool)
                for it in imgs:
                    x, y, w, h = it["rect"]
                    a0, b0 = int(np.ceil(x / 25.4 * 600)) + 1, int(np.ceil(y / 25.4 * 600)) + 1
                    a1, b1 = int(np.floor((x + w) / 25.4 * 600)) - 1, int(np.floor((y + h) / 25.4 * 600)) - 1
                    rmask[b0:b1, a0:a1] = True
                fp = footprint(std[0])[:diff.shape[0], :diff.shape[1]]
                fitz.TOOLS.set_aa_level(0)
                aa0 = int(np.any(render(doc)[r0:r0 + rs.shape[0], c0:c0 + rs.shape[1]] != render(std), axis=2).sum())
                fitz.TOOLS.set_aa_level(8)
                out["T4"] = {"render_px": list(rs.shape[:2]), "raster_region_px": int(rmask.sum()),
                             "raster_region_px_under_vector_strokes": int((rmask & fp).sum()),
                             "differing_px_raster_away_from_strokes": int((diff & rmask & ~fp).sum()),
                             "differing_px_raster_under_strokes": int((diff & rmask & fp).sum()),
                             "max_channel_diff_under_strokes": int(dmax[rmask & fp].max()) if (rmask & fp).any() else 0,
                             "differing_px_vector_regions": int((diff & ~rmask).sum()),
                             "differing_share_vector_regions": float((diff & ~rmask).sum() / max(1, (~rmask).sum())),
                             "differing_px_total_aa_off": aa0}
                out["T4"]["pass"] = out["T4"]["differing_px_raster_away_from_strokes"] == 0
                out["T4"]["differing_px_away_from_strokes_total"] = int((diff & ~fp).sum())
                d5 = np.any(rh != ref_host, axis=2)
                inside = np.zeros(d5.shape, bool)
                c1 = int(np.ceil((x0 + S["W_mm"]) / 25.4 * 600))
                r1 = int(np.ceil((y0 + S["H_mm"]) / 25.4 * 600))
                inside[r0:r1, c0:c1] = True
                out["T5_pixels"] = {"differing_px_outside_bbox": int((d5 & ~inside).sum()), "pass": int((d5 & ~inside).sum()) == 0}
            # T7: fonts, text, dashes (host page)
            fonts = [f[3] for f in page.get_fonts(full=True)]
            ftypes = [f[2] for f in page.get_fonts(full=True)]
            want = []
            for it in S["items"]:
                if it["type"] == "text":
                    want += [q for q in it["str"].split("\n") if q.strip()]
                elif it["type"] == "colorbar":
                    want += list(it["ticklabels"]) + ([it["label"]] if it.get("label") else [])
                    if it.get("below_swatch"):
                        want.append(it["below_swatch"]["label"])
            got = [q[0] for q in spans(page)]
            missing = [w for w in want if w not in got]
            dashes_spec = sorted({tuple(float(v) for v in it["dash"]) for it in lines if it.get("dash")})
            dashes_pdf = sorted({tuple(d) for d in HX["dashes"] if len(d)})
            dash_ok = all(any(len(sd) == len(pd) and np.max(np.abs(np.subtract(sd, pd))) <= 1e-9 for pd in dashes_pdf) for sd in dashes_spec)
            out[f"T7_{tag}"] = {"fonts": sorted(set(fonts)), "font_types": sorted(set(ftypes)),
                                "arial_regular": any(f.endswith("ArialMT") for f in fonts),
                                "arial_bold_needed": any(it.get("weight") == "bold" for it in S["items"] if it["type"] == "text"),
                                "arial_bold": any(f.endswith("Arial-BoldMT") for f in fonts),
                                "n_text_expected": len(want), "missing_text": missing, "dashes_spec_pt": dashes_spec,
                                "dashes_pdf_pt": dashes_pdf, "dashes_match": dash_ok}
            t7 = out[f"T7_{tag}"]
            t7["pass"] = (t7["arial_regular"] and (t7["arial_bold"] or not t7["arial_bold_needed"]) and not missing and dash_ok
                          and all(t in ("TrueType", "Type0") for t in t7["font_types"]))
            # T9: polygons, extend triangles, swatch (content-stream colour operands)
            fills = [p["fill"] for p in host_paths if p["fill"] is not None]
            need = []
            for it in cbs:
                lut = np.asarray(it["lut"], float)
                if it.get("extend", "none") in ("min", "both"):
                    need.append(("extend min", lut[0]))
                if it.get("extend", "none") in ("max", "both"):
                    need.append(("extend max", lut[-1]))
                if it.get("below_swatch"):
                    need.append(("swatch", np.asarray(it["below_swatch"]["color"], float)))
            for it in polys:
                if it["face"] != "none":
                    need.append(("polygon face", np.asarray(it["face"], float)))
            fill_ok = [(n, [float(v) for v in c], any(np.max(np.abs(np.asarray(f) - c)) <= TOL_COLOUR for f in fills)) for n, c in need]
            out[f"T9_{tag}"] = {"fills": [list(f) for f in fill_ok], "polygon_vertex_max_abs_mm": dpv if len(pv) else None,
                                "n_polygon_vertices": int(len(pv))}
            out[f"T9_{tag}"]["pass"] = all(f[2] for f in fill_ok) and dpv <= TOL_MM
        out["pass_all"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict) and "pass" in v)
        res["packages"][pid] = out
    res["pass_all"] = all(p["pass_all"] for p in res["packages"].values())
    res["script_md5"] = md5(__file__)
    res["pdf_exact_md5"] = md5(Path(__file__).resolve().parent / "pdf_exact.py")
    (base / "test_draw_spec_pdf.json").write_text(json.dumps(res, indent=1, default=str))
    for pid, p in res["packages"].items():
        print(pid, {k: v.get("pass") for k, v in p.items() if isinstance(v, dict)})
    print("pass_all", res["pass_all"])


if __name__ == "__main__":
    main()
