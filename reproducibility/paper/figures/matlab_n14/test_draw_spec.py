#!/usr/bin/env python3
"""test_draw_spec.py (EXEC-FIG, stage 1): composition half of the draw_spec tests T1, T5, T6, T8 (MAP_SPEC_V4 section 5).

For every package given (plus a synthetic package holding every item type, written here to $M/check/synth/Synth):
  * standalone page via compose() (= draw_spec(fig, spec, 0, 0));
  * host figure 180 x 170 mm with its own axes, line and text; the panel placed at the pixel-aligned offset
    (25.4, 50.8) mm = (600, 1200) px at 600 dpi and at the arbitrary offset (17.37, 43.91) mm; a host-only figure
    (identical host, no panel) for T5;
  * T1: PDFs written with warnings as errors (missing glyph / font fallback = error);
  * T5: rcParams, host axes limits and positions unchanged, exactly one new Axes;
  * T6: v3 figlib layout_checks / line_width_check (copied below from v3 figures/code/figlib.py,
    md5 fff5103bb0c9bad2f5ee51f4c9494c40, unchanged except STYLE limits passed in) on the host;
  * T8: md5 changed, px changed, bbox outside the figure, pdf.fonttype 3, constrained layout: each must raise.
The PDF-level tests (T2, T3, T4, T5 pixels, T7, T9) run locally on the written PDFs (test_draw_spec_pdf.py, PyMuPDF).
Usage: test_draw_spec.py <out_dir> <spec.json> [<spec.json> ...]
"""
import copy
import hashlib
import json
import re
import shutil
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.collections  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.text  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv4_compose as MC  # noqa: E402

MM = 1 / 25.4
OFFSETS = {"A": (25.4, 50.8), "B": (17.37, 43.91)}
HOST_MM = (180.0, 170.0)
STYLE = {"fs_min": 6.0, "lw_min": 0.5}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- copied from v3 figlib.py (md5 fff5103b...)
def layout_checks(fig):
    """Text collisions, text outside the figure, text below the minimum size."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    all_tick_labels, drawn_tick_labels = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                all_tick_labels.update((id(tk.label1), id(tk.label2)))
            if not ax.axison or not axis.get_visible():
                continue
            for tk in axis._update_ticks():
                drawn_tick_labels.update((id(tk.label1), id(tk.label2)))
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()
             and t.get_alpha() != 0 and (id(t) not in all_tick_labels or id(t) in drawn_tick_labels)]
    bbs = []
    out = {"text_overlaps": [], "outside_figure": [], "text_below_min_pt": [], "mathtext_scripts": [],
           "lines_below_min_pt": line_width_check(fig)}
    for t in texts:
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width == 0:
            continue
        bbs.append((t.get_text()[:30], bb))
        tol = 1.0
        if bb.x0 < fb.x0 - tol or bb.x1 > fb.x1 + tol or bb.y0 < fb.y0 - tol or bb.y1 > fb.y1 + tol:
            out["outside_figure"].append(t.get_text()[:40])
        if t.get_fontsize() < STYLE["fs_min"] - 1e-6:
            out["text_below_min_pt"].append([t.get_text()[:30], t.get_fontsize()])
        if re.search(r"\$[^$]*[_^][^$]*\$", t.get_text()):
            out["mathtext_scripts"].append(t.get_text()[:40])
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i][1], bbs[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.0 and oy > 1.0:
                out["text_overlaps"].append([bbs[i][0], bbs[j][0]])
    return out


def line_width_check(fig):
    lo = STYLE["lw_min"] - 1e-6
    bad = []

    def vis_alpha(c):
        try:
            return to_rgba(c)[3] > 0
        except (ValueError, TypeError):
            return False

    for a in fig.findobj(lambda o: o.get_visible() if hasattr(o, "get_visible") else False):
        if isinstance(a, matplotlib.lines.Line2D):
            if a.get_linestyle() not in ("None", "none", " ", "") and 0 < a.get_linewidth() < lo and len(a.get_xdata()):
                bad.append(["line", a.get_label()[:20], a.get_linewidth()])
            if a.get_marker() not in (None, "None", "none", " ", "") and 0 < a.get_markeredgewidth() < lo \
                    and vis_alpha(a.get_markeredgecolor()):
                bad.append(["marker edge", a.get_label()[:20], a.get_markeredgewidth()])
        elif isinstance(a, matplotlib.collections.Collection):
            if not len(a.get_paths()):
                continue
            lws = np.atleast_1d(a.get_linewidths())
            ecs = a.get_edgecolors()
            if len(ecs) and np.any(np.asarray(ecs)[:, 3] > 0) and np.any((lws > 0) & (lws < lo)):
                bad.append([type(a).__name__, a.get_label()[:20], float(lws[(lws > 0) & (lws < lo)].min())])
        elif isinstance(a, matplotlib.patches.Patch):
            if 0 < a.get_linewidth() < lo and vis_alpha(a.get_edgecolor()) and a.get_edgecolor()[3] > 0:
                bad.append([type(a).__name__, a.get_label()[:20], a.get_linewidth()])
    return bad
# ---------------------------------------------------------------- end of copy


def synth_package(root):
    """A package holding every item type (image, lines solid/dashed, markers, polygon, text with non-ASCII,
    colour bars: horizontal extend both + below swatch, vertical extend max, horizontal with the label at the right)."""
    d = root / "Synth"
    (d / "rasters").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261208)
    img = rng.integers(0, 256, size=(170, 251, 3), dtype=np.uint8)     # odd sizes; 251 px over 9.9 mm = 644 dpi
    f = d / "rasters" / "Synth__noise.png"
    Image.fromarray(img).save(f)
    lut = np.c_[np.linspace(0.05, 0.95, 256), np.linspace(0.9, 0.1, 256), np.full(256, 0.4)].round(6).tolist()
    items = [
        {"type": "image", "name": "noise", "file": "rasters/Synth__noise.png", "md5": md5(f), "px": [251, 170],
         "rect": [6.0, 6.0, 9.9, 6.705]},
        {"type": "lines", "polylines": [[[6.0, 15.0], [20.0, 15.0], [25.0, 19.0]], [[6.0, 21.0], [30.0, 21.5]]],
         "color": [0.0980392156862745, 0.0980392156862745, 0.0980392156862745], "lw": 0.6, "dash": []},
        {"type": "lines", "polylines": [[[6.0, 24.0], [30.0, 24.0]]], "color": [1.0, 1.0, 1.0], "lw": 0.6, "dash": [1.6, 1.0]},
        {"type": "lines", "polylines": [[[6.0, 26.0], [30.0, 26.0]]], "color": [0.4313725490196079, 0.13725490196078433, 0.592156862745098],
         "lw": 0.7, "dash": [3.0, 1.0, 0.6, 1.0]},
        {"type": "markers", "xy": [[34.0, 8.0], [36.5, 8.0], [39.0, 8.0]], "size": 1.1, "face": [0.1, 0.1, 0.1], "edge": "none", "lw": 0},
        {"type": "markers", "xy": [[34.0, 11.0], [36.5, 11.0]], "size": 2.6, "face": "none", "edge": [0.1, 0.1, 0.1], "lw": 0.5},
        {"type": "polygon", "xy": [[34.0, 14.0], [40.0, 14.0], [40.0, 17.0], [34.0, 17.0]], "face": [0.831, 0.831, 0.831],
         "edge": [0.4, 0.4, 0.4], "lw": 0.5},
        {"type": "polygon", "xy": [[42.0, 14.0], [46.0, 17.0], [42.0, 17.0]], "face": "none", "edge": [0.1, 0.1, 0.1], "lw": 0.5},
        {"type": "text", "x": 20.0, "y": 31.0, "str": "partial ρ − 0.5 µV", "size": 6.0, "weight": "normal",
         "color": [0.1, 0.1, 0.1], "ha": "center", "va": "baseline", "rotation": 0},
        {"type": "text", "x": 45.0, "y": 31.0, "str": "MEG", "size": 7.0, "weight": "bold", "color": [0.1, 0.1, 0.1],
         "ha": "left", "va": "baseline", "rotation": 0},
        {"type": "text", "x": 52.0, "y": 20.0, "str": "rotated", "size": 6.0, "weight": "normal", "color": [0.1, 0.1, 0.1],
         "ha": "center", "va": "center", "rotation": 90},
        {"type": "colorbar", "name": "cb_h", "rect": [12.0, 36.0, 26.0, 1.4], "orient": "h", "lut": lut, "clim": [0.5, 2.0],
         "ticks": [0.5, 1.0, 2.0], "ticklabels": ["0.5", "1", "2"], "tick_mm": 0.8, "label": "group map / threshold",
         "fs_tick": 6.0, "fs_label": 6.5, "lw": 0.5, "color": [0.0980392156862745] * 3, "extend": "both",
         "below_swatch": {"color": [0.6588235294117647] * 3, "label": "< 0.5", "w_mm": 2.4, "gap_mm": 1.2}},
        {"type": "colorbar", "name": "cb_v", "rect": [58.0, 8.0, 1.5, 20.0], "orient": "v", "lut": lut, "clim": [-6.0, 6.0],
         "ticks": [-6.0, 0.0, 6.0], "ticklabels": ["−6", "0", "6"], "tick_mm": 0.8, "label": "t",
         "fs_tick": 6.0, "fs_label": 6.5, "lw": 0.5, "color": [0.0980392156862745] * 3, "extend": "max"},
        {"type": "colorbar", "name": "cb_r", "rect": [12.0, 46.0, 18.0, 1.3], "orient": "h", "lut": lut, "clim": [0.0, 7.9],
         "ticks": [0.0, 7.9], "ticklabels": ["0", "7.9"], "tick_mm": 0.8, "label": "fT/cm", "label_side": "right",
         "fs_tick": 6.0, "fs_label": 6.5, "lw": 0.5, "color": [0.0980392156862745] * 3, "extend": "none"},
    ]
    sp = {"schema": MC.SCHEMA, "panel_id": "Synth", "stem": "Synth", "W_mm": 70.0, "H_mm": 52.0, "origin": "top-left",
          "letter_zone_mm": [0, 0, 4, 4], "items": items, "provenance": {"what": "synthetic test package (test_draw_spec.py)"}}
    (d / "spec.json").write_text(json.dumps(sp))
    return d / "spec.json"


def host_figure(with_axes=True):
    fig = Figure(figsize=(HOST_MM[0] * MM, HOST_MM[1] * MM), dpi=600, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([10 / HOST_MM[0], 1 - 40 / HOST_MM[1], 60 / HOST_MM[0], 30 / HOST_MM[1]], label="host")
    ax.plot([0, 1, 2], [0, 1, 0.5], color="#191919", lw=0.9)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1.2)
    ax.tick_params(labelsize=6, width=0.5)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    fig.text(120 / HOST_MM[0], 1 - 8 / HOST_MM[1], "host text", fontsize=6.5)
    return fig, ax


def save(fig, f):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.savefig(f, format="pdf", metadata={"Creator": "test_draw_spec.py", "CreationDate": None})


def snapshot(fig, ax):
    return {"rc": {k: repr(v) for k, v in matplotlib.rcParams.items()}, "n_axes": len(fig.axes),
            "host_pos": [float(v) for v in ax.get_position().bounds], "host_xlim": list(ax.get_xlim()),
            "host_ylim": list(ax.get_ylim()), "figsize": list(fig.get_size_inches())}


def must_raise(fn):
    try:
        fn()
    except ValueError as e:
        return {"raised": True, "message": str(e)[:160]}
    return {"raised": False}


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    matplotlib.rcParams.update(MC.RC)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    specs = [synth_package(out)] + [Path(s) for s in sys.argv[2:]]
    res = {"module": str(Path(MC.__file__).resolve()), "module_md5": md5(MC.__file__), "matplotlib": matplotlib.__version__,
           "offsets_mm": OFFSETS, "host_mm": HOST_MM, "packages": {}}
    fig0, ax0 = host_figure()
    save(fig0, out / "host_only.pdf")
    for sp in specs:
        S = json.loads(sp.read_text())
        pid = S["panel_id"]
        r = {"spec": str(sp), "spec_md5": md5(sp), "W_mm": S["W_mm"], "H_mm": S["H_mm"]}
        man = MC.compose(sp, out, stem=f"{pid}__standalone")
        r["standalone"] = {"pdf": man["outputs"]["pdf"], "pdf_md5": man["outputs"]["pdf_md5"], "png": man["outputs"]["png"],
                           "letter_zone_violations": man.get("letter_zone_violations"), "text_overlaps": man["text_overlaps"],
                           "text_outside_page": man["text_outside_page"], "min_font_pt": man["min_font_pt"],
                           "min_stroke_pt": man["min_stroke_pt"], "min_image_dpi": man["min_image_dpi"]}
        for tag, (x0, y0) in OFFSETS.items():
            fig, ax = host_figure()
            before = snapshot(fig, ax)
            ret = MC.draw_spec(fig, sp, x0, y0)
            after = snapshot(fig, ax)
            f = out / f"{pid}__host_{tag}.pdf"
            save(fig, f)
            lc = layout_checks(fig)
            panel_texts = {t.get_text()[:30] for t in ret["texts"]}
            r[f"host_{tag}"] = {
                "pdf": str(f), "pdf_md5": md5(f), "bbox_mm": ret["bbox_mm"], "min_image_dpi": ret["min_image_dpi"],
                "images": [{k: v for k, v in i.items() if k != "artist"} for i in ret["images"]],
                "T5_rc_unchanged": before["rc"] == after["rc"], "T5_host_axes_unchanged":
                    all(before[k] == after[k] for k in ("host_pos", "host_xlim", "host_ylim", "figsize")),
                "T5_new_axes": after["n_axes"] - before["n_axes"],
                "T6_layout_checks": lc,
                "T6_panel_text_overlaps": [p for p in lc["text_overlaps"] if p[0] in panel_texts and p[1] in panel_texts],
                "texts": [[t.get_text(), float(t.get_fontsize())] for t in ret["texts"]]}
        # T8 failure modes (on a temporary copy of the package)
        tmp = out / f"_t8_{pid}"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(sp.parent, tmp)
        S2 = copy.deepcopy(S)
        ki = [k for k, it in enumerate(S2["items"]) if it["type"] == "image"][0]
        S2["items"][ki]["md5"] = "0" * 32
        (tmp / "spec_md5.json").write_text(json.dumps(S2))
        S3 = copy.deepcopy(S)
        S3["items"][ki]["px"] = [S3["items"][ki]["px"][0] + 1, S3["items"][ki]["px"][1]]
        (tmp / "spec_px.json").write_text(json.dumps(S3))
        t8 = {}
        fig, _ = host_figure()
        t8["md5_changed"] = must_raise(lambda: MC.draw_spec(fig, tmp / "spec_md5.json", 10, 10))
        fig, _ = host_figure()
        t8["px_changed"] = must_raise(lambda: MC.draw_spec(fig, tmp / "spec_px.json", 10, 10))
        fig, _ = host_figure()
        t8["bbox_outside"] = must_raise(lambda: MC.draw_spec(fig, sp, HOST_MM[0] - S["W_mm"] + 0.01, 0))
        fig, _ = host_figure()
        with matplotlib.rc_context({"pdf.fonttype": 3}):
            t8["fonttype_3"] = must_raise(lambda: MC.draw_spec(fig, sp, 10, 10))
        figc = Figure(figsize=(HOST_MM[0] * MM, HOST_MM[1] * MM), layout="constrained")
        FigureCanvasAgg(figc)
        t8["constrained_layout"] = must_raise(lambda: MC.draw_spec(figc, sp, 10, 10))
        shutil.rmtree(tmp)
        r["T8"] = t8
        r["T8_all_raise"] = all(v["raised"] for v in t8.values())
        res["packages"][pid] = r
    res["host_only_pdf"] = str(out / "host_only.pdf")
    res["host_only_pdf_md5"] = md5(out / "host_only.pdf")
    res["summary"] = {pid: {"T1_pdfs_written": True, "T5_rc_unchanged": all(r[f"host_{t}"]["T5_rc_unchanged"] for t in OFFSETS),
                            "T5_host_axes_unchanged": all(r[f"host_{t}"]["T5_host_axes_unchanged"] for t in OFFSETS),
                            "T5_one_new_axes": all(r[f"host_{t}"]["T5_new_axes"] == 1 for t in OFFSETS),
                            "T6_no_small_text": all(not r[f"host_{t}"]["T6_layout_checks"]["text_below_min_pt"] for t in OFFSETS),
                            "T6_no_thin_strokes": all(not r[f"host_{t}"]["T6_layout_checks"]["lines_below_min_pt"] for t in OFFSETS),
                            "T6_no_text_outside": all(not r[f"host_{t}"]["T6_layout_checks"]["outside_figure"] for t in OFFSETS),
                            "T6_no_panel_text_overlaps": all(not r[f"host_{t}"]["T6_panel_text_overlaps"] for t in OFFSETS),
                            "T8_all_raise": r["T8_all_raise"],
                            "letter_zone_free": not r["standalone"]["letter_zone_violations"]}
                      for pid, r in res["packages"].items()}
    res["provenance"] = {"script": str(Path(__file__).resolve()), "script_md5": md5(__file__), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "test_draw_spec.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
