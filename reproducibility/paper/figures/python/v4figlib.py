# v4figlib.py -- EXEC-FIGD v4 figure library (2026-12-08).
# SOURCE: v3 figures/code/figlib.py, md5 fff5103bb0c9bad2f5ee51f4c9494c40, copied VERBATIM below the
# "BEGIN v3 figlib" line; the frozen v3 file is not modified. The v4 section at the end overrides:
#   OUT (-> $F/out), NAMES (WN §11/§12 binding names), modality colours/markers, and adds a registry-key
#   ledger (Fig4) that writes v4 caption facts (every number: registry key or NEEDS_KEY + values file).
# ---------------------------------------- BEGIN v3 figlib (verbatim) ----------------------------------------
"""figlib.py -- shared helpers for the v3 figures (W-F, 2026-12-06).

House style (BRIEF_WF_FIGS rule 3): Nature double column 180 mm (single 88 mm), Arial,
text >= 6 pt, lines 0.5-1 pt, bold lowercase 8-pt panel letters, no titles inside figures.
One categorical palette for the seven methods (colour follows the method), validated with the
dataviz validator (see palette_validation.json). Diverging maps: two hues + neutral midpoint.
Sequential maps: one hue.

Rules (rule 1): every plotted value is read from a v3 result file at run time; every number drawn
as text goes through Fig.num(), which records value, file and field in the figure's key ledger.
Floats in this file are layout constants (LAYOUT/STYLE dicts or '# lint: layout' lines).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"  # at most 4 cores (brief constraint)

import hashlib  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.collections  # noqa: E402

ROOT = Path(__import__("os").environ["RSA_MEEG_ROOT"])  # lint: quote (directory name)
V = ROOT / "revision_20261204_v3"
SIM = V / "sim" / "results"
SIMQC = V / "sim" / "qc" / "ssim_g3"
REAL = V / "real" / "results"
GROUP = REAL / "group"
FIGDIR = V / "figures"
OUT = FIGDIR / "out"
CODE = FIGDIR / "code"
FSAVG_SRC = ROOT / "analysis" / "corrected_MEG_anatomical_geometry_v1" / "fsaverage-ico4-src.fif"
FSAVG_SURF = ROOT / "subjects" / "fsaverage" / "surf"

# ---------------------------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------------------------
STYLE = {
    "mm_per_inch": 25.4, "w2": 180.0, "w1": 88.0, "font": ["Arial", "Helvetica"],
    "fs_tick": 6.0, "fs_label": 6.5, "fs_text": 6.5, "fs_letter": 8.0, "fs_min": 6.0,
    "lw_axis": 0.5, "lw_data": 0.9, "lw_thin": 0.5, "lw_max": 1.0, "lw_min": 0.5, "dpi_png": 300, "dpi_raster": 600,
    "tick_len": 2.0, "ink": "#191919", "ink2": "#666666", "hair": "#c2c2c2", "span": "#ededed",
    "letter_dx_mm": 1.0, "letter_dy_mm": 1.0,
}
# Method palette (validated: palette_validation.json). Display order U1, U2, U3, M1, M2, M2d, M2e, DEC.
METHOD_ORDER = ["U1", "U2", "U3", "M1", "M2", "M2d", "M2e"]
COLOURS = {
    "U1": "#f47230",   # orange  -- model-free variance map
    "U2": "#6a4ce2",   # violet  -- feature regression (encoding)
    "U3": "#00b894",   # aqua    -- neighbourhood variance map
    "M1": "#257de0",   # blue    -- correlation RSA
    "M2": "#008a17",   # green   -- crossnobis, full noise normalisation
    "M2d": "#ee7fac",  # magenta -- crossnobis, diagonal normalisation
    "M2e": "#f2a600",  # yellow  -- crossnobis, no normalisation
    "DEC": "#ec4647",  # red     -- decoding (real data only)
    "GFP": "#8c8c8c",  # neutral grey -- global-field-power RDM (reference, not a categorical hue)
    "F": "#4d4d4d",    # neutral dark grey -- per-channel F (model-free reference)
    "PSF": "#4d4d4d",  # neutral dark grey -- noise-free point spread
    "XN": "#262626",   # near-black neutral -- crossnobis pooled over normalisations (Fig 3); assigned to no method
}
NAMES = {  # SYNTHESIS_STORY_v2 section 1 names table
    "U1": "variance map", "U2": "feature regression", "U3": "neighbourhood variance map",
    "M1": "correlation RSA", "M2": "full-normalisation crossnobis", "M2d": "diagonal crossnobis",
    "M2e": "unnormalised crossnobis", "DEC": "decoding", "GFP": "GFP RDM", "F": "F (per channel)",
    "PSF": "point spread (noise-free)",
}
SHORT = {"U1": "U1", "U2": "U2", "U3": "U3", "M1": "M1", "M2": "M2", "M2d": "M2d", "M2e": "M2e"}
SEQ_BLUE = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#08264f"]
DIV_STOPS = ["#0e3d7e", "#1b64be", "#519ced", "#b6d5f8", "#efefef", "#f7c1c1", "#f07a7a", "#d42f30", "#8f1b1c"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
CMAP_DIV = LinearSegmentedColormap.from_list("div_blue_red", DIV_STOPS)
SULC_GREYS = ("#d4d4d4", "#a8a8a8")  # gyrus, sulcus
BARS = {"h_mm": 0.8, "gap_mm": 0.7}  # lint: layout
SURF = {"shade_min": 0.62, "shade_gain": 0.38, "edge_lw": 0.55, "pad_frac": 0.02, "dash": (0, (4.0, 2.0)),  # lint: param (numerical constant, not data)
        "face_min_vertices": 2}  # one rule for fill and outline: a face belongs to a set when >= 2 of its 3 vertices do
RENDER_RULE = (f"flat per-face colour: a face is coloured when at least {SURF['face_min_vertices']} of its 3 vertices are "
               "shown, with the mean of those shown vertices (the same rule that defines which faces an outline encloses), "
               "otherwise background grey; no interpolation")
# running tally for the outlined-face fill check in brain(); written to the provenance by Fig.save()
BRAIN_FILL = {"outline_sets_inside_shown": 0, "outlined_faces_checked": 0, "outlined_faces_unfilled": 0,
              "outline_sets_not_inside_shown": 0}


def mm(v):
    return v / STYLE["mm_per_inch"]


# content-height crop (lead rulings 2026-12-09; F13 adds the top band): a composed figure whose empty band below the
# lowest ink (above the highest ink) exceeds band_max_mm is saved with its page cut at that ink + margin_mm (ink -
# margin_mm); explicit Bbox, width kept, never bbox_inches='tight'. Ink = any pixel not pure white in a dpi_png render
# of the whole page.
CROP = {"band_max_mm": 5.0, "margin_mm": 2.0, "step_mm": 0.1}  # lint: param (page geometry, not data)


def ink_extent(source, dpi=None):
    """(first ink row, last ink row, n rows, n cols) of a figure rendered at dpi, or of a PNG file."""
    if isinstance(source, (str, Path)):
        a = plt.imread(str(source))
    else:
        buf = io.BytesIO()
        source.savefig(buf, format="png", dpi=dpi)
        buf.seek(0)
        a = plt.imread(buf)
    ink = (a[..., :3] < 1.0).any(axis=2)
    if a.shape[-1] == 4:
        ink &= a[..., 3] > 0
    rows = np.flatnonzero(ink.any(axis=1))
    return int(rows[0]), int(rows[-1]), int(a.shape[0]), int(a.shape[1])


def _cut(band):
    if band <= CROP["band_max_mm"]:
        return 0.0
    return round(math.floor(round((band - CROP["margin_mm"]) / CROP["step_mm"], 6)) * CROP["step_mm"], 3)


def content_crop(fig):
    """Top and bottom crop for fig under CROP: returns (Bbox in inches or None, record)."""
    dpi = STYLE["dpi_png"]
    px_mm = STYLE["mm_per_inch"] / dpi
    W, H = (fig.get_size_inches() * STYLE["mm_per_inch"]).tolist()
    r0, r1, nr, _ = ink_extent(fig, dpi)
    band = (nr - 1 - r1) * px_mm   # empty rows below the last ink row (the bottom pixel row ends at the page edge)
    top = r0 * px_mm               # empty rows above the first ink row
    cb, ct = _cut(band), _cut(top)
    rec = {"rule": CROP, "uncropped_mm": [round(W, 3), round(H, 3)], "bottom_band_mm": round(band, 3),
           "top_band_mm": round(top, 3), "measured_at_dpi": dpi, "cut_top_mm": ct, "cut_bottom_mm": cb,
           "ink_rows": r1 - r0 + 1,
           "cropped": bool(cb or ct)}
    Hn = round(H - cb - ct, 3)
    rec.update(size_mm=[round(W, 3), Hn], top_band_after_mm=round(top - ct, 3),
               bottom_band_after_mm=round(band - cb, 3))
    if not rec["cropped"]:
        return None, rec
    mi = STYLE["mm_per_inch"]
    return Bbox.from_bounds(0.0, cb / mi, W / mi, Hn / mi), rec


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": STYLE["font"], "font.size": STYLE["fs_text"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.linewidth": STYLE["lw_axis"], "lines.linewidth": STYLE["lw_data"],
        "xtick.major.width": STYLE["lw_axis"], "ytick.major.width": STYLE["lw_axis"],
        "xtick.major.size": STYLE["tick_len"], "ytick.major.size": STYLE["tick_len"],
        "xtick.labelsize": STYLE["fs_tick"], "ytick.labelsize": STYLE["fs_tick"],
        "axes.labelsize": STYLE["fs_label"], "axes.titlesize": STYLE["fs_label"],
        "axes.edgecolor": STYLE["ink"], "axes.labelcolor": STYLE["ink"], "xtick.color": STYLE["ink"],
        "ytick.color": STYLE["ink"], "text.color": STYLE["ink"], "legend.fontsize": STYLE["fs_text"],
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 2.0, "axes.labelpad": 1.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,  # lint: layout
        "patch.linewidth": STYLE["lw_thin"], "hatch.linewidth": STYLE["lw_thin"],
        "savefig.dpi": STYLE["dpi_raster"],
    })


def figure(width_mm, height_mm):
    style()
    return plt.figure(figsize=(mm(width_mm), mm(height_mm)))


def axes_mm(fig, x, y, w, h, **kw):
    """Axes placed in mm from the top-left corner of the figure."""
    W, H = fig.get_size_inches() * STYLE["mm_per_inch"]
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def letter(fig, x, y, s):
    """Bold lowercase 8-pt panel letter at (x, y) mm from the top-left corner."""
    W, H = fig.get_size_inches() * STYLE["mm_per_inch"]
    return fig.text(x / W, 1 - y / H, s, fontsize=STYLE["fs_letter"], fontweight="bold", ha="left", va="top")


def ftext(fig, x, y, s, **kw):
    W, H = fig.get_size_inches() * STYLE["mm_per_inch"]
    kw.setdefault("fontsize", STYLE["fs_text"])
    return fig.text(x / W, 1 - y / H, s, **kw)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(V))
    except ValueError:
        return str(p)


def fmt_p(p, n_signs=None):
    """p for display: exact sign-flip minimum shown as k/N when p*N is a small integer, else 2 s.f."""
    if n_signs:
        k = p * n_signs
        if abs(k - round(k)) < 1e-6 and round(k) <= 2:  # lint: param (k/N display rule for the smallest exact p)
            return f"{int(round(k))}/{int(n_signs):,}"
    if p >= 0.1:  # lint: param (display rule: 2 decimals at p >= .1)
        return f"{p:.2f}"
    return f"{p:.2g}" if p >= 0.0001 else f"{p:.1e}"  # lint: param (display rule)


def fmt_num(v, nd=2):
    return f"{v:.{nd}f}".replace("-", "−")


def minus(s):
    return str(s).replace("-", "−")


# ---------------------------------------------------------------------------------------------
# provenance, key ledger and caption facts
# ---------------------------------------------------------------------------------------------
class Fig:
    def __init__(self, stem, script_file, pattern_codes):
        self.stem = stem
        self.script = Path(script_file).resolve()
        self.inputs = {}
        self.ledger = []
        self.facts = {"figure": stem, "pattern_codes": pattern_codes, "panels": {}}
        self.t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.notes = []

    def add(self, path):
        p = Path(path).resolve()
        if str(p) not in self.inputs:
            self.inputs[str(p)] = md5(p)
        return p

    def json(self, path):
        p = self.add(path)
        with open(p) as f:
            return json.load(f)

    def npz(self, path):
        p = self.add(path)
        return np.load(p, allow_pickle=False)

    def num(self, panel, shown, value, file, field, note=None):
        """Record one annotated number; returns the display string."""
        e = {"panel": panel, "shown_as": shown, "value": value if not isinstance(value, np.generic) else value.item(),
             "file": rel(file), "field": field}
        if note:
            e["derivation"] = note
        self.ledger.append(e)
        return shown

    def panel(self, key, **facts):
        self.facts["panels"].setdefault(key, {}).update(facts)

    def save(self, fig, extra=None):
        OUT.mkdir(parents=True, exist_ok=True)
        box, crop = content_crop(fig)
        checks = layout_checks(fig, box)   # text inside the saved (cropped) page
        pdf, png = OUT / f"{self.stem}.pdf", OUT / f"{self.stem}.png"
        kw = {"bbox_inches": box} if box is not None else {}
        fig.savefig(pdf, metadata={"CreationDate": None}, dpi=STYLE["dpi_raster"], **kw)
        fig.savefig(png, dpi=STYLE["dpi_png"], **kw)
        plt.close(fig)
        # the saved PNG keeps every ink row: same top band, same ink height, bottom band = band after the cut
        px_mm = STYLE["mm_per_inch"] / STYLE["dpi_png"]
        q0, q1, qr, qc = ink_extent(png)
        crop["saved_png"] = {"px": [qc, qr], "top_band_mm": round(q0 * px_mm, 3),
                             "bottom_band_mm": round((qr - 1 - q1) * px_mm, 3)}
        tol = 1.5 * px_mm  # lint: param (one pixel of rounding either side)
        assert abs(crop["saved_png"]["top_band_mm"] - crop["top_band_after_mm"]) <= tol + px_mm, crop
        assert abs(crop["saved_png"]["bottom_band_mm"] - crop["bottom_band_after_mm"]) <= tol + px_mm, crop
        # no ink row lost: the saved ink height equals the uncropped ink height (+-2 rows of sub-pixel resampling)
        crop["saved_png"]["ink_rows"] = q1 - q0 + 1
        assert abs(crop["saved_png"]["ink_rows"] - crop["ink_rows"]) <= 2, crop
        size = [round(v, 1) for v in crop["size_mm"]]
        self.facts["page_mm"] = size
        self.facts["page_crop"] = {k: crop[k] for k in ("cropped", "uncropped_mm", "top_band_mm", "bottom_band_mm",
                                                        "cut_top_mm", "cut_bottom_mm")}
        lib = Path(__file__).resolve()
        prov = {
            "figure": self.stem, "outputs": {pdf.name: md5(pdf), png.name: md5(png)}, "size_mm": size,
            "png_dpi": STYLE["dpi_png"], "pdf_raster_dpi_for_rasterized_layers": STYLE["dpi_raster"],
            "pattern_codes": self.facts["pattern_codes"],
            "script": str(self.script), "script_md5": md5(self.script), "figlib": str(lib), "figlib_md5": md5(lib),
            "inputs_md5": dict(self.inputs), "key_ledger": self.ledger, "n_annotated_numbers": len(self.ledger),
            "layout_checks": checks, "page_crop": crop, "notes": self.notes, "started": self.t0,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
            "python": sys.version.split()[0], "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "thread_caps": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                           "VECLIB_MAXIMUM_THREADS")},
        }
        if any(BRAIN_FILL.values()):
            prov["brain_fill_check"] = dict(BRAIN_FILL, rule=RENDER_RULE)
            print("brain fill check:", BRAIN_FILL)
        if extra:
            prov.update(extra)
        with open(OUT / f"{self.stem}.provenance.json", "w") as f:
            json.dump(prov, f, indent=1, ensure_ascii=False, default=_default)
        self.facts["source_files"] = sorted(rel(p) for p in self.inputs)
        with open(OUT / f"{self.stem}.caption_facts.json", "w") as f:
            json.dump(self.facts, f, indent=1, ensure_ascii=False, default=_default)
        print(self.stem, "page", size, "crop", crop["cropped"], "top", crop["cut_top_mm"], "bottom", crop["cut_bottom_mm"])
        print(self.stem, "saved;", "overlaps:", len(checks["text_overlaps"]), "outside:", len(checks["outside_figure"]),
              "small_text:", len(checks["text_below_min_pt"]), "mathtext_scripts:", len(checks["mathtext_scripts"]),
              "thin_lines:", len(checks["lines_below_min_pt"]), checks["lines_below_min_pt"][:6])
        return prov


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def layout_checks(fig, page=None):
    """Text collisions, text outside the saved page (the figure, or the crop Bbox in inches), text below the minimum
    size."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox if page is None else Bbox.from_bounds(page.x0 * fig.dpi, page.y0 * fig.dpi, page.width * fig.dpi,
                                                        page.height * fig.dpi)
    # tick labels of ticks outside the view limits exist as Text objects but are not drawn: skip them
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
        tol = 1.0  # lint: param (numerical constant, not data)
        if bb.x0 < fb.x0 - tol or bb.x1 > fb.x1 + tol or bb.y0 < fb.y0 - tol or bb.y1 > fb.y1 + tol:
            out["outside_figure"].append(t.get_text()[:40])
        if t.get_fontsize() < STYLE["fs_min"] - 1e-6:  # lint: param (numerical constant, not data)
            out["text_below_min_pt"].append([t.get_text()[:30], t.get_fontsize()])
        if re.search(r"\$[^$]*[_^][^$]*\$", t.get_text()):  # mathtext sub/superscripts render at 0.7x the size
            out["mathtext_scripts"].append(t.get_text()[:40])
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i][1], bbs[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.0 and oy > 1.0:  # lint: param (numerical constant, not data)
                out["text_overlaps"].append([bbs[i][0], bbs[j][0]])
    return out


def line_width_check(fig):
    """Drawn strokes thinner than STYLE lw_min (lines, marker edges, collection and patch edges with a visible
    edge colour). Zero widths (no stroke) are not strokes."""
    lo = STYLE["lw_min"] - 1e-6  # lint: param (float tolerance)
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
            if not len(a.get_paths()):  # e.g. empty colour-bar divider collections: nothing is drawn
                continue
            lws = np.atleast_1d(a.get_linewidths())
            ecs = a.get_edgecolors()
            if len(ecs) and np.any(np.asarray(ecs)[:, 3] > 0) and np.any((lws > 0) & (lws < lo)):
                bad.append([type(a).__name__, a.get_label()[:20], float(lws[(lws > 0) & (lws < lo)].min())])
        elif isinstance(a, matplotlib.patches.Patch):
            if 0 < a.get_linewidth() < lo and vis_alpha(a.get_edgecolor()) and a.get_edgecolor()[3] > 0:
                bad.append([type(a).__name__, a.get_label()[:20], a.get_linewidth()])
    return bad


# ---------------------------------------------------------------------------------------------
# axes helpers
# ---------------------------------------------------------------------------------------------
def clean(ax, left=True, bottom=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False, labelleft=False)
    if not bottom:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False, labelbottom=False)
    return ax


def win_centres(windows):
    w = np.asarray(windows, float)
    return w.mean(axis=1)


def cluster_bars(ax, clusters, windows, y, colour, alpha_cl, h_mm=None, open_bar=False, open_lw=None):
    """Two-sided cluster bars: one bar per cluster with p_fwer < alpha_cl, from the start of its first window to the
    end of its last window (the cluster's reported span). Spans that touch or overlap (neighbouring windows overlap)
    are split at the midpoint of the shared stretch and separated by a gap of BARS gap_mm, so that every cluster is its
    own bar. Positive clusters: filled bars; negative clusters: open bars (white fill, edge in the trace colour).
    open_bar=True draws every bar open (method style, Fig 4a F1; edge open_lw pt).
    Call after the axis limits are final (the bar height and gap are set in mm). Returns the drawn clusters."""
    fig = ax.figure
    W, H = fig.get_size_inches() * STYLE["mm_per_inch"]
    pos = ax.get_position()
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    sx = (x_hi - x_lo) / (pos.width * W)
    sy = (y_hi - y_lo) / (pos.height * H)
    sel = sorted([(i, c) for i, c in enumerate(clusters) if c["p_fwer"] < alpha_cl],
                 key=lambda t: windows[t[1]["start_win"]][0])
    spans = [(windows[c["start_win"]][0], windows[c["end_win"]][1]) for _, c in sel]
    edges = [list(sp) for sp in spans]
    for k in range(len(edges) - 1):
        if edges[k][1] >= edges[k + 1][0]:
            b = (edges[k][1] + edges[k + 1][0]) / 2
            g = BARS["gap_mm"] * sx / 2
            edges[k][1], edges[k + 1][0] = b - g, b + g
    h = (h_mm or BARS["h_mm"]) * sy
    drawn = []
    for (i, c), (x0, x1), (s0, s1) in zip(sel, edges, spans):
        neg = c["sign"] == "negative" or open_bar
        ax.add_patch(matplotlib.patches.Rectangle((x0, y - h / 2), x1 - x0, h, fc="white" if neg else colour, ec=colour,
                                                  lw=(open_lw or STYLE["lw_thin"]) if neg else STYLE["lw_thin"],
                                                  clip_on=False, zorder=5))
        drawn.append({"index": i, "sign": c["sign"], "start_ms": s0, "end_ms": s1, "drawn_from_ms": x0,
                      "drawn_to_ms": x1, "p_fwer": c["p_fwer"], "style": "open bar" if neg else "filled bar"})
    return drawn


# ---------------------------------------------------------------------------------------------
# cortical surface rendering (fsaverage ico4, inflated, flat per-face colours; no interpolation)
# ---------------------------------------------------------------------------------------------
_SURF_CACHE = {}


def fsavg(fig_obj=None):
    """fsaverage ico4 geometry in the vertex order of every v3 map: lh vertno then rh vertno."""
    if "geo" in _SURF_CACHE:
        if fig_obj is not None:
            for p in _SURF_CACHE["files"]:
                fig_obj.add(p)
        return _SURF_CACHE["geo"]
    import mne
    import nibabel
    src = mne.read_source_spaces(FSAVG_SRC, verbose=False)
    files = [FSAVG_SRC]
    geo = {}
    off = 0
    for h, s in zip(("lh", "rh"), src):
        vno = s["vertno"]
        remap = -np.ones(s["np"], dtype=np.int64)
        remap[vno] = np.arange(vno.size)
        tri = remap[s["use_tris"]]
        assert np.all(tri >= 0)
        rr, _ = mne.read_surface(FSAVG_SURF / f"{h}.inflated")
        sulc = nibabel.freesurfer.read_morph_data(str(FSAVG_SURF / f"{h}.sulc"))
        files += [FSAVG_SURF / f"{h}.inflated", FSAVG_SURF / f"{h}.sulc"]
        geo[h] = {"rr": rr[vno], "tri": tri, "sulc": sulc[vno], "offset": off, "n": vno.size}
        off += vno.size
    _SURF_CACHE["geo"] = geo
    _SURF_CACHE["files"] = files
    if fig_obj is not None:
        for p in files:
            fig_obj.add(p)
    return geo


def _view(h, view):
    """Screen axes (x, y) and depth for a lateral or medial view."""
    lateral_left = (h == "lh") == (view == "lateral")
    if lateral_left:  # camera on -x: anterior (+y) to the left; depth = distance from the camera (larger = farther)
        return lambda r: (-r[:, 1], r[:, 2], r[:, 0])
    return lambda r: (r[:, 1], r[:, 2], -r[:, 0])


def brain(ax, h, values, cmap, vmin, vmax, view="lateral", mask=None, outline_sets=(), outline_styles=(),
          rasterized=True):
    """Draw one hemisphere. values: per-vertex array for the whole 5124-vertex space (NaN or ~mask -> background).
    outline_sets: list of boolean vertex masks (whole space) whose boundary is drawn."""
    geo = fsavg()
    g = geo[h]
    sl = slice(g["offset"], g["offset"] + g["n"])
    v = np.asarray(values, float)[sl]
    show = np.isfinite(v) if mask is None else (np.asarray(mask)[sl] & np.isfinite(v))
    proj = _view(h, view)
    x, y, d = proj(g["rr"])
    tri = g["tri"]
    P = np.stack([np.c_[x[tri[:, k]], y[tri[:, k]]] for k in range(3)], axis=1)
    depth = d[tri].mean(axis=1)
    # face normals for shading (screen-facing component)
    a, b, c = g["rr"][tri[:, 0]], g["rr"][tri[:, 1]], g["rr"][tri[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12  # lint: param (numerical constant, not data)
    cam = np.array([-1.0, 0.0, 0.0]) if ((h == "lh") == (view == "lateral")) else np.array([1.0, 0.0, 0.0])  # lint: param (numerical constant, not data)
    facing = n @ cam
    shade = SURF["shade_min"] + SURF["shade_gain"] * np.clip(facing, 0, 1)
    sul = g["sulc"][tri].mean(axis=1) > 0
    base = np.where(sul[:, None], np.array(to_rgb(SULC_GREYS[1]))[None, :], np.array(to_rgb(SULC_GREYS[0]))[None, :])
    sv = show[tri]
    nsh = sv.sum(axis=1)
    fshow = nsh >= SURF["face_min_vertices"]  # same rule as the outlines below
    fval = np.where(fshow, np.where(sv, np.nan_to_num(v[tri]), 0).sum(axis=1) / np.maximum(nsh, 1), np.nan)
    col = base.copy()
    if fshow.any():
        nv = np.clip((fval[fshow] - vmin) / (vmax - vmin), 0, 1)
        col[fshow] = np.asarray(cmap(nv))[:, :3]
    col = col * shade[:, None]
    order = np.argsort(depth)[::-1]  # far first (depth = distance along the viewing ray: larger = farther)
    vis = facing > -0.05  # lint: param (cull back faces with a small tolerance)
    order = order[vis[order]]
    pc = PolyCollection(P[order], facecolors=col[order], edgecolors="none", linewidths=0, antialiased=False)
    pc.set_rasterized(rasterized)
    ax.add_collection(pc)
    for k, (mset, st) in enumerate(zip(outline_sets, outline_styles)):
        m = np.asarray(mset, bool)[sl]
        fin = m[tri].sum(axis=1) >= SURF["face_min_vertices"]
        if not (m & ~show).any():  # every outlined vertex is shown -> every outlined visible face must be filled
            bad = int((fin & vis & ~fshow).sum())
            BRAIN_FILL["outline_sets_inside_shown"] += 1
            BRAIN_FILL["outlined_faces_checked"] += int((fin & vis).sum())
            BRAIN_FILL["outlined_faces_unfilled"] += bad
            assert bad == 0, f"{bad} outlined faces left unfilled"
        else:
            BRAIN_FILL["outline_sets_not_inside_shown"] += 1
        segs = _boundary(tri, fin, x, y, vis)
        if segs:
            lc = LineCollection(segs, colors=st.get("color", STYLE["ink"]), linewidths=st.get("lw", SURF["edge_lw"]),
                                linestyles=st.get("ls", "solid"))
            lc.set_rasterized(rasterized)
            ax.add_collection(lc)
    pad = SURF["pad_frac"] * (x.max() - x.min())
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _boundary(tri, fin, x, y, vis):
    """Boundary of the in-set faces (visible faces only): edges shared by exactly one in-set face, chained
    into polylines so that a dash pattern runs continuously along the outline (2-point segments restart
    the dash at every mesh edge and render as a solid line). Open chains start at odd-degree vertices;
    the rest are closed loops."""
    from collections import Counter, defaultdict
    cnt = Counter()
    for f in np.flatnonzero(fin & vis):
        t = tri[f]
        for e in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            cnt[tuple(sorted(e))] += 1
    edges = [e for e, c in cnt.items() if c == 1]
    adj = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        adj[a].append(i)
        adj[b].append(i)
    used = np.zeros(len(edges), bool)
    starts = [v for v in adj if len(adj[v]) % 2 == 1] + list(adj)
    lines = []
    for s in starts:
        while any(not used[i] for i in adj[s]):
            path, v = [s], s
            while True:
                cand = [i for i in adj[v] if not used[i]]
                if not cand:
                    break
                used[cand[0]] = True
                a, b = edges[cand[0]]
                v = b if a == v else a
                path.append(v)
                if v == s:
                    break
            lines.append([(x[p], y[p]) for p in path])
    assert used.all()
    return lines


def nodes_mask(nodes, n_total):
    m = np.zeros(n_total, bool)
    m[np.asarray(nodes, int)] = True
    return m


# ---------------------------------------------------------------------------------------------
# sensor topography (own azimuthal projection of v3 mean sensor positions; mne draws the map)
# ---------------------------------------------------------------------------------------------
def sensor_xy(pos_mm):
    """Least-squares sphere fit to the sensor positions, then azimuthal equidistant projection.
    Returns 2D positions in metres (head-outline radius = fitted radius) and the radius."""
    p = np.asarray(pos_mm, float) / 1000.0  # lint: param (numerical constant, not data)
    A = np.c_[2 * p, np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
    c = sol[:3]
    r = np.sqrt(sol[3] + (c ** 2).sum())
    q = p - c
    rho = np.linalg.norm(q, axis=1)
    theta = np.arccos(np.clip(q[:, 2] / rho, -1, 1))
    phi = np.arctan2(q[:, 1], q[:, 0])
    rad = theta / (np.pi / 2) * r
    return np.c_[rad * np.cos(phi), rad * np.sin(phi)], r


def grad_pairs(names):
    """Indices of gradiometer pairs (same name stem, last digit 2/3)."""
    stems = {}
    for i, n in enumerate(names):
        stems.setdefault(str(n)[:-1], []).append(i)
    keys = sorted(stems)
    return keys, [stems[k] for k in keys]


def topo(ax, data, xy, r, cmap, vlim, mask=None, mask_style=None):
    import mne
    ms = mask_style or dict(marker="o", markerfacecolor="none", markeredgecolor=STYLE["ink"], linewidth=0,
                            markersize=1.6, markeredgewidth=STYLE["lw_thin"])  # lint: layout
    im, _ = mne.viz.plot_topomap(np.asarray(data, float), xy, axes=ax, cmap=cmap, vlim=vlim, sensors=False,
                                 mask=mask, mask_params=ms, contours=0, image_interp="linear",
                                 extrapolate="local", sphere=np.array([0.0, 0.0, 0.0, r]), show=False,  # lint: param (numerical constant, not data)
                                 outlines="head")
    for ln in ax.lines:
        if ln.get_marker() in (None, "", "None", " "):   # head outline only; mask markers keep linewidth 0
            ln.set_linewidth(STYLE["lw_thin"])
            ln.set_color(STYLE["ink"])
    return im


def cbar(fig, cax, mappable, label, ticks=None, orientation="vertical", extend="neither"):
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, extend=extend)
    cb.outline.set_linewidth(STYLE["lw_thin"])
    cb.ax.tick_params(labelsize=STYLE["fs_tick"], width=STYLE["lw_thin"], length=STYLE["tick_len"])
    cb.set_label(label, fontsize=STYLE["fs_label"], labelpad=1.5)  # lint: layout
    if ticks is not None:
        cb.set_ticks(ticks, labels=[minus(f"{t:g}") for t in ticks])
    return cb


def floor_sig(v, sig=2):
    """Truncate |v| to `sig` significant digits (colour-bar end ticks that stay inside the limits)."""
    if v == 0:
        return 0.0  # lint: param (numerical constant, not data)
    d = 10 ** (np.floor(np.log10(abs(v))) - (sig - 1))
    return float(np.sign(v) * np.floor(abs(v) / d) * d)


def scalar_mappable(cmap, vmin, vmax):
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin, vmax), cmap=cmap)
    sm.set_array([])
    return sm


# ---------------------------------------------------------------------------------------------
# cluster-level alpha for the real-data displays
# ---------------------------------------------------------------------------------------------
SIM_CONFIG = V / "sim" / "code" / "sim_config.json"
MS_CONFIG = FIGDIR / "inputs" / "config_A.json"


def cluster_alpha(F, panel):
    """FWER level at which a real-data cluster is drawn as significant: the manuscript's {{cfg:stats/alpha/value}}.
    The manuscript renderer resolves cfg tokens from local_integrity/config_A.json (v3_numbers.DEFAULT_CONFIG); a
    read-only copy sits in figures/inputs/config_A.json (md5 recorded in inputs_md5). The real-data result files store
    only the cluster-forming threshold."""
    a = F.json(MS_CONFIG)["stats"]["alpha"]["value"]
    F.num(panel, f"{a:g}", a, MS_CONFIG, "stats/alpha/value",
          note="manuscript cfg token {{cfg:stats/alpha/value}} (source local_integrity/config_A.json, "
               "copy in figures/inputs)")
    return a
# ---------------------------------------- END v3 figlib (verbatim) ------------------------------------------


# =============================================================================================
# v4 section (EXEC-FIGD). Everything below overrides or extends the verbatim v3 code above.
# =============================================================================================
F4 = FIGDIR / "v4"
OUT = F4 / "out"                      # Fig.save() reads the module global OUT at call time
PANELS = F4 / "panels"
CODE_MAPS = F4 / "code_maps"
MAPS = F4 / "maps"
REGISTRY_MD5 = "387e8101af025f2b5f27b1953932b0ab"   # S1-A1 pin (resolved locally; see check_keys.py)
V3_BASE_INDEX_MD5 = "ccffe3eace775ebd9d429c1c9ce40332"
NAMES = {  # WN §9 table + §11/§12 (binding); real-data rows carry no code except U1
    "U1": "cross-validated ANOVA map", "U2": "encoding model", "U3": "neighbourhood ANOVA map",
    "M1": "correlation RSA", "M2": "crossnobis with full normalisation",
    "M2d": "crossnobis with diagonal normalisation", "M2e": "crossnobis without normalisation",
    "F": "classic F map", "PSF": "point spread (noise-free)",
    "DEC": "decoding", "GFP": "GFP RDM", "Freal": "per-channel F",
    "RSAcorr": "RSA, correlation distance", "RSAxn": "RSA, crossnobis distance", "ENC": "encoding model",
}
MOD = {"MEG": "#6e2397", "EEG": "#b54d98", "JOINT": "#191919"}      # FIG_SPEC §2; validated (palette report)
MOD_MARKER = {"MEG": "o", "EEG": "^", "JOINT": "D"}                   # Fig 6c mapping (S1-A1)
MOD_LS = {"MEG": "-", "EEG": (0, (3.0, 1.6)), "JOINT": (0, (4.0, 1.2, 1.0, 1.2))}
MOD_LABEL = {"MEG": "MEG", "EEG": "EEG", "JOINT": "JOINT", "MEG2": "MEG ×2", "EEG2": "EEG ×2"}  # lead ruling 2026-12-09: JOINT
# four-way category fills (v3 style): solid / hatched / light tint / white with hair edge
CAT4 = ["only_true", "true_plus_false", "only_false", "none"]


def tint(c, a=0.30):
    """Colour c mixed with white: weight a on the colour."""
    return tuple(1 - a + a * x for x in to_rgb(c))


class Fig4(Fig):
    """v3 Fig + a registry-key ledger. key(): a number with a pinned registry key (v4 named key or v3 num: key).
    nk(): a NEEDS_KEY number with its values file and field. Both are written to caption_facts['numbers']."""

    def __init__(self, stem, script_file, pattern_codes):
        super().__init__(stem, script_file, pattern_codes)
        self.numbers = []
        self.facts["registry_md5"] = REGISTRY_MD5

    def key(self, panel, shown, value, key, note=None):
        v = value.item() if isinstance(value, np.generic) else value
        e = {"panel": panel, "shown_as": shown, "value": v, "key": key}
        if note:
            e["note"] = note
        self.numbers.append(e)
        return shown

    def nk(self, panel, shown, value, values_file, field, derivation=None):
        v = value.item() if isinstance(value, np.generic) else value
        e = {"panel": panel, "shown_as": shown, "value": v, "key": "NEEDS_KEY", "values_file": rel(values_file),
             "field": field}
        if derivation:
            e["derivation"] = derivation
        self.numbers.append(e)
        return shown

    def save(self, fig, extra=None):
        self.facts["numbers"] = self.numbers
        ex = {"registry_md5": REGISTRY_MD5, "v3_base_index_md5": V3_BASE_INDEX_MD5}
        if extra:
            ex.update(extra)
        return super().save(fig, ex)


def save_values(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_default)
    return md5(path)


def jget(obj, path):
    """Value at a JSON path (list of keys / indices; or a '/'-separated string)."""
    if isinstance(path, str):
        path = [int(p) if p.lstrip("-").isdigit() and isinstance(obj, list) else p for p in path.split("/")]
    o = obj
    for p in path:
        o = o[int(p)] if isinstance(o, list) else o[p]
    return o


def num_key(file_rel_v3, path):
    """v3 base-index key: num:<file relative to v3/>:<json path joined by '/'>."""
    return f"num:{file_rel_v3}:{'/'.join(str(p) for p in path)}"


GS_REL = "results_remote/real/group/group_sensor.json"
GSRC_REL = "results_remote/real/group/group_source.json"
GTM_REL = "results_remote/real/group/group_theory_models.json"
F3B_REL = "results_remote/real/group/group_fig3b.json"
QD_REL = "manuscript/derived/q3_derived.json"


def letter4(fig, x0, y0, s):
    """Panel letter inside the panel's own 4 x 4 mm top-left zone (MAP_SPEC A9; FIG_SPEC S1 m14)."""
    t = letter(fig, x0 + 0.3, y0 + 0.2, s)
    t.set_gid(f"panel_letter_{s}")
    return t


def zone_check(fig, boxes):
    """Text items (other than the panel letters) whose bbox enters a panel's 4 x 4 mm letter zone, and text items
    of one panel that leave the figure. boxes: {letter: (x0, y0, w, h)} in mm."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches() * STYLE["mm_per_inch"]
    px_per_mm = fig.dpi / STYLE["mm_per_inch"]
    bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or str(t.get_gid() or "").startswith("panel_letter_"):
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width == 0:
            continue
        x0, x1 = bb.x0 / px_per_mm, bb.x1 / px_per_mm
        y0, y1 = H - bb.y1 / px_per_mm, H - bb.y0 / px_per_mm
        for k, (bx, by, bw, bh) in boxes.items():
            if x1 > bx + 0.05 and x0 < bx + 4.0 and y1 > by + 0.05 and y0 < by + 4.0:
                bad.append([k, t.get_text()[:30]])
    return bad


def place_map(fig, F, panel_id, x0, y0, scale=None, panel_letter=None):
    """Compose an EXEC-FIG A package with draw_spec (only after $F/code_maps holds the DONE file; S1 m14).
    scale: optional uniform enlargement (top-left corner kept; text and line widths stay in pt), applied by moving the
    package's own axes, capped so that every raster stays at >= DPI_FLOOR and the panel stays on the page.
    panel_letter: the figure's letter for this package when it differs from the package name (Fig 2 relabel, F5)."""
    done = CODE_MAPS / "DONE_draw_spec.json"
    spec = MAPS / panel_id / "spec.json"
    if not done.is_file() or not spec.is_file():
        F.notes.append(f"{panel_id}: A package not composed (DONE file present: {done.is_file()}, spec present: "
                       f"{spec.is_file()})")
        return None
    sys.path.insert(0, str(CODE_MAPS))
    import mv4_compose  # noqa: E402
    res = mv4_compose.draw_spec(fig, str(spec), x0, y0)
    if scale is not None:
        res = _scale_package(fig, res, scale)
    F.add(spec)
    for im in res.get("images", []):
        if im.get("file"):        # raster images; colour bars are drawn from the spec's lookup tables (no file)
            F.add(spec.parent / im["file"])
    F.add(Path(mv4_compose.__file__))
    vj = spec.parent / "values.json"
    F.facts.setdefault("map_packages", {})[panel_id] = {
        "spec": rel(spec), "spec_md5": md5(spec), "origin_mm": [x0, y0], "bbox_mm": res.get("bbox_mm"),
        "min_image_dpi": res.get("min_image_dpi"), "mv4_compose_md5": md5(Path(mv4_compose.__file__)),
        "scale": res.get("scale", 1.0), "scale_record": res.get("scale_record"), "panel_letter": panel_letter,
        "values_json": rel(vj) if vj.is_file() else None, "values_json_md5": md5(vj) if vj.is_file() else None}
    if vj.is_file():   # the package's own number ledger (EXEC-FIG keys), carried into this figure's caption facts
        F.add(vj)
        pl = panel_letter or (panel_id[3:] if panel_id[3] == "S" else panel_id[-1])
        for e in json.loads(vj.read_text()).get("numbers", []):
            F.numbers.append(dict(e, panel=pl, executor="EXEC-FIG", package=panel_id))
    return res


DPI_FLOOR = 600.0  # lint: param (raster floor for composed A panels, FIG_SPEC composition rule)


def _scale_package(fig, res, want):
    """Enlarge a draw_spec panel uniformly about its top-left corner by min(want, dpi cap, page cap)."""
    W, H = fig.get_size_inches() * STYLE["mm_per_inch"]
    x0, y0, x1, y1 = res["bbox_mm"]
    dpi_cap = res["min_image_dpi"] / DPI_FLOOR if res.get("min_image_dpi") else want
    page_cap = min((W - x0) / (x1 - x0), (H - y0) / (y1 - y0))
    s = math.floor(min(want, dpi_cap, page_cap) * 100) / 100
    ax = res["axes"]
    pos = ax.get_position()
    ax.set_position([pos.x0, pos.y1 - pos.height * s, pos.width * s, pos.height * s])
    out = dict(res)
    out["scale"] = s
    out["scale_record"] = {"requested": want, "dpi_cap": round(dpi_cap, 4), "page_cap": round(page_cap, 4),
                           "applied": s, "dpi_floor": DPI_FLOOR, "unscaled_min_image_dpi": res.get("min_image_dpi")}
    out["bbox_mm"] = [x0, y0, x0 + (x1 - x0) * s, y0 + (y1 - y0) * s]
    imgs = []
    for d in res.get("images", []):
        q = {k: v for k, v in d.items() if k != "artist"}
        r = d["rect_mm"]
        q["rect_mm"] = [x0 + (r[0] - x0) * s, y0 + (r[1] - y0) * s, r[2] * s, r[3] * s]
        q["dpi_x"], q["dpi_y"] = d["dpi_x"] / s, d["dpi_y"] / s
        imgs.append(q)
    out["images"] = imgs
    out["min_image_dpi"] = min(min(i["dpi_x"], i["dpi_y"]) for i in imgs) if imgs else None
    assert out["min_image_dpi"] is None or out["min_image_dpi"] >= DPI_FLOOR - 1e-6, out["min_image_dpi"]
    return out


def block_text(thr, rnd):
    """Null-file block of an FWER validation round, as the registry 'file_block' op: n<first>-n<last> (width 4)."""
    files = thr["validation_files_round2" if int(rnd) == 2 else "validation_files"]
    ids = [int(re.match(r"^n(\d+)\.npz$", Path(f).name).group(1)) for f in files]
    assert ids == list(range(ids[0], ids[0] + len(ids))), "non-consecutive null files"
    return f"n{ids[0]:04d}-n{ids[-1]:04d}", len(ids)


def q1_heads(F):
    """q1v4.design.n_heads.{meg,eeg} from their registry source (B0_inventory.json virtual_groups)."""
    b0 = F.json(SIM / "B0_inventory.json")
    return {"meg": int(b0["virtual_groups"]["N_meg"]), "eeg": int(b0["virtual_groups"]["N_eeg"])}
