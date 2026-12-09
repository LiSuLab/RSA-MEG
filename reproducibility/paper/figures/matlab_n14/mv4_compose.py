#!/usr/bin/env python3
"""mv4_compose.py (v4) - place a matlab_v4 map-panel spec into a matplotlib Figure (draw_spec) or onto its own page.

MATLAB computes everything (interpolation, colour lookup, cortex rendering, outline geometry, positions) and writes a
spec: lossless PNG rasters plus vector items, all in mm from the panel's top-left corner. This module only places them:
  * images: imshow(interpolation='none', resample=False) -> embedded unsampled in the PDF (FlateDecode, original pixels);
  * lines / markers / polygons: vector paths (widths in pt; dash patterns in pt, never scaled by the line width);
  * text: TrueType text (pdf.fonttype 42), Arial;
  * colour bars: a lossless image of the given lookup table (each pixel = the entry of the value at its centre,
    >= 630 dpi along both axes), a frame, optional extend triangles (end colours of the table) and a below-range swatch
    (its label left of it), outward ticks and labels; the bar label sits below a horizontal bar (or at its right end
    with label_side 'right') and right of a vertical bar.
Paths are created with path.simplify off, so every spec vertex is kept.
Text extents for colour-bar label placement come from font metrics (TextToPath), not from a renderer, so a panel is
laid out identically on its own page and inside another figure.

API (EXEC-FIGD imports this; importing has no side effects):
    draw_spec(fig, spec_path, x0_mm, y0_mm, *, verify_md5=True, zorder=10) -> dict
CLI (standalone pages, same code path: draw_spec(fig, spec, 0, 0)):
    mv4_compose.py <out_dir> <spec.json> [<spec.json> ...]
Spec schemas: 'mv4-panel-spec-1' (v4 packages: panel_id, raster paths relative to the spec folder, letter_zone_mm) and
the legacy prototype specs (no 'schema' key: stem, absolute raster paths). Any other schema raises.
"""
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
from matplotlib import font_manager, rc_context
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon
from matplotlib.textpath import TextToPath
import numpy as np
from PIL import Image

SCHEMA = "mv4-panel-spec-1"
PNG_DPI = 600
CB_DPI = 630
MM = 1 / 25.4
PT_MM = 25.4 / 72
TOL_MM = 1e-9
VA = {"middle": "center", "center": "center", "top": "top", "bottom": "bottom", "baseline": "baseline", "cap": "top"}
_T2P = TextToPath()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def rgbf(c):
    if isinstance(c, str):
        return c
    return tuple(float(v) for v in c)


def _text_wh_mm(s, size_pt, weight="normal"):
    """Width and layout-box height of a one-line string in mm, from the font metrics (no renderer). The height is that
    of matplotlib's text box: max(height of the string, height of "lp"), each including the descent."""
    prop = FontProperties(family="Arial", size=size_pt, weight=weight)
    w, h, d = _T2P.get_text_width_height_descent(s, prop, ismath=False)
    _, hlp, _ = _T2P.get_text_width_height_descent("lp", prop, ismath=False)
    return w * PT_MM, max(h, hlp) * PT_MM


def load_spec(spec_path, verify_md5=True):
    """Read a spec, resolve raster paths, verify raster md5 and pixel size. Returns (spec dict, resolved files)."""
    spec_path = Path(spec_path)
    sp = json.loads(spec_path.read_text())
    schema = sp.get("schema")
    if schema not in (SCHEMA, None):
        raise ValueError(f"unknown spec schema {schema!r} in {spec_path}")
    base = spec_path.parent
    files = {}
    for k, it in enumerate(sp["items"]):
        if it["type"] != "image":
            continue
        f = Path(it["file"])
        if not f.is_absolute():
            if schema is None:
                raise ValueError(f"legacy spec with a relative raster path: {it['file']}")
            f = base / f
        if verify_md5 and md5(f) != it["md5"]:
            raise ValueError(f"raster md5 differs from the spec: {f}")
        with Image.open(f) as im:
            if list(im.size) != [int(v) for v in it["px"]]:
                raise ValueError(f"raster pixel size {list(im.size)} differs from the spec {it['px']}: {f}")
        files[k] = f
    return sp, files


def _colorbar(ax, it, z, rec):
    x, y, w, h = [float(v) for v in it["rect"]]
    lut = np.asarray(it["lut"], float)
    n = len(lut)
    c0, c1 = [float(v) for v in it["clim"]]
    orient = it["orient"]
    nx, ny = int(np.ceil(w * MM * CB_DPI)), int(np.ceil(h * MM * CB_DPI))
    if orient == "h":
        f = (np.arange(nx) + 0.5) / nx
        idx = np.minimum((f * n).astype(int), n - 1)
        img = np.repeat(lut[idx][None, :, :], ny, 0)
    else:
        f = (np.arange(ny) + 0.5) / ny
        idx = np.minimum((f * n).astype(int), n - 1)[::-1]          # row 0 = top = high end
        img = np.repeat(lut[idx][:, None, :], nx, 1)
    img8 = np.round(img * 255).astype(np.uint8)
    im = ax.imshow(img8, extent=(x, x + w, y + h, y), interpolation="none", resample=False, origin="upper",
                   aspect="auto", zorder=z, clip_on=False)
    rec["images"].append({"name": it.get("name", "colorbar"), "what": "colorbar", "rect_mm": [x, y, w, h], "px": [nx, ny],
                          "dpi_x": nx / (w * MM), "dpi_y": ny / (h * MM), "lut_entries": n, "artist": im})
    ink = rgbf(it["color"])
    lw = float(it["lw"])
    ext = it.get("extend", "none") or "none"
    el = float(it.get("extend_mm", h if orient == "h" else w))
    # frame (with the extend triangles as part of the outline, as matplotlib colour bars)
    if orient == "h":
        pts = [(x, y)] + ([(x - el, y + h / 2)] if ext in ("min", "both") else []) + [(x, y + h), (x + w, y + h)] + \
              ([(x + w + el, y + h / 2)] if ext in ("max", "both") else []) + [(x + w, y), (x, y)]
        tri_lo = [(x, y), (x - el, y + h / 2), (x, y + h)]
        tri_hi = [(x + w, y), (x + w + el, y + h / 2), (x + w, y + h)]
    else:
        pts = [(x, y + h)] + ([(x + w / 2, y + h + el)] if ext in ("min", "both") else []) + [(x + w, y + h), (x + w, y)] + \
              ([(x + w / 2, y - el)] if ext in ("max", "both") else []) + [(x, y), (x, y + h)]
        tri_lo = [(x, y + h), (x + w / 2, y + h + el), (x + w, y + h)]
        tri_hi = [(x, y), (x + w / 2, y - el), (x + w, y)]
    if ext in ("min", "both"):
        p = Polygon(tri_lo, closed=True, facecolor=tuple(lut[0]), edgecolor="none", lw=0, zorder=z, clip_on=False)
        ax.add_patch(p)
        rec["artists"].append(p)
    if ext in ("max", "both"):
        p = Polygon(tri_hi, closed=True, facecolor=tuple(lut[-1]), edgecolor="none", lw=0, zorder=z, clip_on=False)
        ax.add_patch(p)
        rec["artists"].append(p)
    fr, = ax.plot([q[0] for q in pts], [q[1] for q in pts], color=ink, lw=lw, solid_joinstyle="miter", zorder=z + 0.1,
                  clip_on=False)
    rec["artists"].append(fr)
    texts = []
    tmm = float(it["tick_mm"])
    fs_t = float(it["fs_tick"])
    tick_ext = []
    for t, s in zip(np.atleast_1d(it["ticks"]), np.atleast_1d(it["ticklabels"])):
        fr_ = (float(t) - c0) / (c1 - c0)
        tw_, th_ = _text_wh_mm(s, fs_t)
        if orient == "h":
            p = x + fr_ * w
            ln, = ax.plot([p, p], [y + h, y + h + tmm], color=ink, lw=lw, solid_capstyle="butt", zorder=z + 0.1, clip_on=False)
            tx = ax.text(p, y + h + tmm + 0.35, s, fontsize=fs_t, ha="center", va="top", color=ink, family="Arial",
                         zorder=z + 0.2, parse_math=False, clip_on=False)
            tick_ext.append(y + h + tmm + 0.35 + th_)
        else:
            p = y + h - fr_ * h
            ln, = ax.plot([x + w, x + w + tmm], [p, p], color=ink, lw=lw, solid_capstyle="butt", zorder=z + 0.1, clip_on=False)
            tx = ax.text(x + w + tmm + 0.35, p, s, fontsize=fs_t, ha="left", va="center", color=ink, family="Arial",
                         zorder=z + 0.2, parse_math=False, clip_on=False)
            tick_ext.append(x + w + tmm + 0.35 + tw_)
        rec["artists"].append(ln)
        texts.append(tx)
    sw = it.get("below_swatch")
    if sw:
        sw_w = float(sw.get("w_mm", h))
        gap = float(sw.get("gap_mm", 1.2)) + (el if ext in ("min", "both") else 0.0)
        if orient != "h":
            raise ValueError("below_swatch is defined for horizontal colour bars only")
        sx = x - gap - sw_w
        sq = Polygon([(sx, y), (sx + sw_w, y), (sx + sw_w, y + h), (sx, y + h)], closed=True, facecolor=rgbf(sw["color"]),
                     edgecolor=ink, lw=lw, joinstyle="miter", zorder=z, clip_on=False)
        ax.add_patch(sq)
        rec["artists"].append(sq)
        tx = ax.text(sx - 0.6, y + h / 2, sw["label"], fontsize=fs_t, ha="right", va="center", color=ink,
                     family="Arial", zorder=z + 0.2, parse_math=False, clip_on=False)      # label left of the swatch
        texts.append(tx)
    if it.get("label"):
        if orient == "h" and it.get("label_side", "below") == "right":
            lab = ax.text(x + w + (el if ext in ("max", "both") else 0.0) + 0.8, y + h / 2, it["label"],
                          fontsize=float(it["fs_label"]), ha="left", va="center", color=ink, family="Arial",
                          zorder=z + 0.2, parse_math=False, clip_on=False)
        elif orient == "h":
            lab = ax.text(x + w / 2, max(tick_ext) + 0.3, it["label"], fontsize=float(it["fs_label"]), ha="center", va="top",
                          color=ink, family="Arial", zorder=z + 0.2, parse_math=False, clip_on=False)
        else:
            lab = ax.text(max(tick_ext) + 0.5, y + h / 2, it["label"], fontsize=float(it["fs_label"]), ha="left", va="center",
                          rotation=90, rotation_mode="default", color=ink, family="Arial", zorder=z + 0.2, parse_math=False,
                          clip_on=False)
        texts.append(lab)
    return texts


def draw_spec(fig, spec_path, x0_mm, y0_mm, *, verify_md5=True, zorder=10):
    """Draw one map-panel package into an existing matplotlib Figure.

    fig          matplotlib.figure.Figure; page coordinates in mm from the figure's top-left corner.
    spec_path    $F/maps/<panel_id>/spec.json (schema 'mv4-panel-spec-1'); raster paths relative to its folder.
    x0_mm, y0_mm the panel's top-left corner in figure mm.
    Returns {panel_id, spec_md5, bbox_mm [x0, y0, x0+W, y0+H], axes, artists, texts,
             images [{name, file, md5, rect_mm (figure mm), px, dpi_x, dpi_y}], min_image_dpi}.
    Raises ValueError if the bbox leaves the figure, a raster md5 / pixel size differs from the spec, the schema is
    unknown, rcParams['pdf.fonttype'] != 42, or the figure has a layout engine. Leaves the host's rcParams, other
    axes and figure size unchanged.
    """
    if matplotlib.rcParams["pdf.fonttype"] != 42:
        raise ValueError("rcParams['pdf.fonttype'] must be 42 (TrueType text)")
    if fig.get_layout_engine() is not None:
        raise ValueError("the figure has a layout engine; draw_spec needs absolute placement")
    spec_path = Path(spec_path)
    sp, files = load_spec(spec_path, verify_md5=verify_md5)
    W, H = float(sp["W_mm"]), float(sp["H_mm"])
    Wf, Hf = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    x0, y0 = float(x0_mm), float(y0_mm)
    if x0 < -TOL_MM or y0 < -TOL_MM or x0 + W > Wf + TOL_MM or y0 + H > Hf + TOL_MM:
        raise ValueError(f"panel bbox [{x0}, {y0}, {x0 + W}, {y0 + H}] mm leaves the {Wf:.6f} x {Hf:.6f} mm figure")
    pid = sp.get("panel_id", sp.get("stem"))
    ax = fig.add_axes([x0 / Wf, 1 - (y0 + H) / Hf, W / Wf, H / Hf], label=f"mv4:{pid}")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_axis_off()
    ax.patch.set_visible(False)
    ax.set_in_layout(False)
    ax.set_zorder(zorder)
    rec = {"artists": [], "images": []}
    texts = []
    with rc_context({"lines.scale_dashes": False, "path.simplify": False}):   # paths keep every spec vertex
        for k, it in enumerate(sp["items"]):
            z = 1 + k
            ty = it["type"]
            if ty == "image":
                f = files[k]
                img = np.asarray(Image.open(f).convert("RGB"))
                x, y, w, h = [float(v) for v in it["rect"]]
                im = ax.imshow(img, extent=(x, x + w, y + h, y), interpolation="none", resample=False, origin="upper",
                               aspect="auto", zorder=z, clip_on=False)
                rec["artists"].append(im)
                rec["images"].append({"name": it["name"], "file": str(f), "md5": it["md5"], "rect_mm": [x, y, w, h],
                                      "px": [img.shape[1], img.shape[0]], "dpi_x": img.shape[1] / (w * MM),
                                      "dpi_y": img.shape[0] / (h * MM), "artist": im})
            elif ty == "lines":
                segs = [np.asarray(p, float).reshape(-1, 2) for p in it["polylines"]]
                dash = it.get("dash") or []
                ls = (0, tuple(float(v) for v in dash)) if len(dash) else "solid"
                cap = it.get("cap") or ("butt" if len(dash) else "round")
                lc = LineCollection(segs, colors=[rgbf(it["color"])], linewidths=float(it["lw"]), linestyles=[ls],
                                    zorder=z, capstyle=cap, joinstyle="round", clip_on=False)
                ax.add_collection(lc)
                rec["artists"].append(lc)
            elif ty == "markers":
                xy = np.asarray(it["xy"], float).reshape(-1, 2)
                face, edge = it["face"], it["edge"]
                ln, = ax.plot(xy[:, 0], xy[:, 1], linestyle="none", marker="o", markersize=float(it["size"]),
                              markerfacecolor="none" if face == "none" else rgbf(face),
                              markeredgecolor="none" if edge == "none" else rgbf(edge),
                              markeredgewidth=float(it["lw"]) if edge != "none" else 0.0, zorder=z, clip_on=False)
                rec["artists"].append(ln)
            elif ty == "polygon":
                xy = np.asarray(it["xy"], float).reshape(-1, 2)
                face, edge = it["face"], it["edge"]
                p = Polygon(xy, closed=True, facecolor="none" if face == "none" else rgbf(face),
                            edgecolor="none" if edge == "none" else rgbf(edge),
                            lw=float(it["lw"]) if edge != "none" else 0.0, joinstyle="miter", zorder=z, clip_on=False)
                ax.add_patch(p)
                rec["artists"].append(p)
            elif ty == "text":
                rot = float(it.get("rotation", 0))
                tx = ax.text(float(it["x"]), float(it["y"]), it["str"], fontsize=float(it["size"]),
                             fontweight=it.get("weight", "normal"), color=rgbf(it["color"]), ha=it.get("ha", "center"),
                             va=VA[it.get("va", "center")], rotation=rot, family="Arial", zorder=z, parse_math=False,
                             linespacing=1.15, rotation_mode="anchor" if rot else "default", clip_on=False)
                texts.append(tx)
            elif ty == "colorbar":
                texts += _colorbar(ax, it, z, rec)
            else:
                raise ValueError(f"unknown item type {ty!r}")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    imgs = []
    for d in rec["images"]:
        q = dict(d)
        q["rect_mm"] = [d["rect_mm"][0] + x0, d["rect_mm"][1] + y0, d["rect_mm"][2], d["rect_mm"][3]]
        imgs.append(q)
    return {"panel_id": pid, "spec": str(spec_path), "spec_md5": md5(spec_path), "bbox_mm": [x0, y0, x0 + W, y0 + H],
            "W_mm": W, "H_mm": H, "letter_zone_mm": sp.get("letter_zone_mm"), "axes": ax, "artists": rec["artists"] + texts,
            "texts": texts, "images": imgs, "min_image_dpi": min(min(i["dpi_x"], i["dpi_y"]) for i in imgs) if imgs else None}


def _bbox_mm(artist, renderer, fig):
    bb = artist.get_window_extent(renderer=renderer)
    H = fig.get_figheight() * 25.4
    k = 25.4 / fig.dpi
    return [bb.x0 * k, H - bb.y1 * k, bb.x1 * k, H - bb.y0 * k]    # x0, y0 (top), x1, y1 (bottom) in page mm


def _item_bboxes(sp):
    """mm bounding boxes of the non-text items (for the letter-zone check)."""
    out = []
    for it in sp["items"]:
        t = it["type"]
        if t in ("image", "colorbar"):
            x, y, w, h = it["rect"]
            out.append((t, [x, y, x + w, y + h]))
        elif t == "lines":
            P = np.concatenate([np.asarray(p, float).reshape(-1, 2) for p in it["polylines"]])
            r = float(it["lw"]) * PT_MM / 2
            out.append((t, [P[:, 0].min() - r, P[:, 1].min() - r, P[:, 0].max() + r, P[:, 1].max() + r]))
        elif t in ("markers", "polygon"):
            P = np.asarray(it["xy"], float).reshape(-1, 2)
            r = (float(it.get("size", 0)) / 2 + float(it.get("lw", 0))) * PT_MM
            out.append((t, [P[:, 0].min() - r, P[:, 1].min() - r, P[:, 0].max() + r, P[:, 1].max() + r]))
    return out


def compose(spec_path, out_dir, stem=None):
    """Standalone page of the spec's size: draw_spec(fig, spec, 0, 0); writes <stem>.pdf, .png, _compose.json."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sp = json.loads(Path(spec_path).read_text())
    W, H = float(sp["W_mm"]), float(sp["H_mm"])
    stem = stem or (f"{sp['panel_id']}_standalone" if sp.get("schema") == SCHEMA else sp["stem"])
    fig = Figure(figsize=(W * MM, H * MM), dpi=PNG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    res = draw_spec(fig, spec_path, 0.0, 0.0)
    r = fig.canvas.get_renderer()
    tb = [(t.get_text(), _bbox_mm(t, r, fig), float(t.get_fontsize())) for t in res["texts"]]
    man = {"spec": str(spec_path), "spec_md5": res["spec_md5"], "panel_id": res["panel_id"], "stem": stem, "page_mm": [W, H],
           "n_items": len(sp["items"]), "counts": {},
           "images": [{k: v for k, v in i.items() if k != "artist"} for i in res["images"]],
           "min_image_dpi": res["min_image_dpi"]}
    for it in sp["items"]:
        man["counts"][it["type"]] = man["counts"].get(it["type"], 0) + 1
    man["all_images_ge_600dpi"] = all(min(i["dpi_x"], i["dpi_y"]) >= 600 for i in man["images"])
    man["text_outside_page"] = [[s, b] for s, b, _ in tb if b[0] < -0.01 or b[1] < -0.01 or b[2] > W + 0.01 or b[3] > H + 0.01]
    ov = []
    for i in range(len(tb)):
        for j in range(i + 1, len(tb)):
            a, b = tb[i][1], tb[j][1]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                ov.append([tb[i][0], tb[j][0]])
    man["text_overlaps"] = ov
    man["min_font_pt"] = min((f for _, _, f in tb), default=None)
    man["text_bboxes_mm"] = [[s, [round(v, 3) for v in b], f] for s, b, f in tb]
    lz = sp.get("letter_zone_mm")
    if lz:
        zx0, zy0, zx1, zy1 = lz
        hit = [s for s, b, _ in tb if b[0] < zx1 and b[2] > zx0 and b[1] < zy1 and b[3] > zy0]
        hit += [t for t, b in _item_bboxes(sp) if b[0] < zx1 and b[2] > zx0 and b[1] < zy1 and b[3] > zy0]
        man["letter_zone_mm"] = lz
        man["letter_zone_violations"] = hit
    lws = []
    for it in sp["items"]:
        if it["type"] in ("lines", "colorbar"):
            lws.append(float(it["lw"]))
        elif it["type"] in ("markers", "polygon") and it["edge"] != "none":
            lws.append(float(it["lw"]))
    man["min_stroke_pt"] = min(lws) if lws else None
    man["max_stroke_pt"] = max(lws) if lws else None
    out_dir = Path(out_dir)
    pdf, png = out_dir / f"{stem}.pdf", out_dir / f"{stem}.png"
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # e.g. a missing glyph or font fallback is an error
        fig.savefig(pdf, format="pdf", metadata={"Creator": "mv4_compose.py (matplotlib)", "CreationDate": None})
        fig.savefig(png, format="png", dpi=PNG_DPI, facecolor="white", metadata={"Software": None})
    with Image.open(png) as im:
        man["png_px"] = list(im.size)
    man["outputs"] = {"pdf": str(pdf), "pdf_md5": md5(pdf), "png": str(png), "png_md5": md5(png)}
    man["provenance"] = {"script": str(Path(__file__).resolve()), "script_md5": md5(Path(__file__).resolve()),
                         "matplotlib": matplotlib.__version__, "numpy": np.__version__,
                         "font_regular": font_manager.findfont(FontProperties(family="Arial")),
                         "font_bold": font_manager.findfont(FontProperties(family="Arial", weight="bold")),
                         "rc": {"pdf.fonttype": matplotlib.rcParams["pdf.fonttype"],
                                "lines.scale_dashes": matplotlib.rcParams["lines.scale_dashes"]},
                         "spec_provenance": sp.get("provenance"), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / f"{stem}_compose.json").write_text(json.dumps(man, indent=1))
    return man


RC = {"pdf.fonttype": 42, "font.family": "Arial", "lines.scale_dashes": False, "image.resample": False, "path.simplify": False,
      "savefig.pad_inches": 0, "savefig.bbox": None, "pdf.compression": 9}


def main():
    matplotlib.use("agg")
    matplotlib.rcParams.update(RC)
    assert font_manager.findfont(FontProperties(family="Arial"), fallback_to_default=False).endswith("Arial.ttf")
    out_dir = sys.argv[1]
    for s in sys.argv[2:]:
        m = compose(s, out_dir)
        print(m["stem"], "images", len(m["images"]), "min dpi %.1f" % (m["min_image_dpi"] or 0), "all>=600", m["all_images_ge_600dpi"],
              "text outside page", len(m["text_outside_page"]), "overlaps", len(m["text_overlaps"]),
              "letter zone", len(m.get("letter_zone_violations", [])), m["outputs"]["pdf_md5"])


if __name__ == "__main__":
    main()
