# fig6_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/fig6.py (md5 887da1ae4c28ea1d8f6bed36c5a8027e); substitutions in figures/v4/code_m14/COPIES.json.
"""fig6.py -- EXEC-FIGD v4 Fig 6 (180 x 160 mm). FIG_SPEC_V4 r1 §3 Fig 6 + S1 alignment (MJ1, m2, 6c).
Panels a (facets 1-2) and b are derived from v3 figures/code/fig3.py (md5 9b154966f39468c58e68da1dcdbcbba4) panel_a and
panel_b; the v3 file is not edited.
  a Sc facet 1 "MEG", facet 2 "EEG": Q2 settings (x = median SD over detected realisations, log scale; y = mean RDM
       fidelity); marker + colour = normalisation, fill = site; fronts per site and family; point-spread lines and the
       6-patch point-spread range; M1 front points labelled with their searchlight radius (mm).
       facet 3 "Exp B": per head x site x modality noise-free point spread (x half-maximum SD, y peak error), inversion
       forward; modality = colour + marker; site = fill; own key block (S1-A1 MJ1)              box (0, 4) 180 x 52
  b I  Q2 marginal means of RDM fidelity with 95 % bootstrap CIs per factor level, MEG and EEG    box (0, 56) 180 x 40
  c L  repetitions, two sub-panels side by side across the full width (lead ruling F11): left, simulated true
       detections (preset) at 2 and 8 repetitions, MEG and EEG; right, story A1 partial rho (H1) with k playbacks
       per word (2, 4, all retained); same x limits and scale (lead D1: each sub-panel ticked at its own data,
       simulation 2 and 8, story 2, 4 and "7-8" at 7.5), one shared centred x label          box (0, 97.5) 180 x 38
Fig 6 composition (lead ruling on CHK-FIG part B F11): empty bands between a, b and c <= 5 mm; F10: every M1 front
point keeps its radius label, placed with leaders into free space (0 label overlaps at >= 6 pt).
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator  # noqa: E402,E501

import v4figlib as FL  # noqa: E402

STEM = "Fig6"
W, H = 180.0, 160.0
BOX = {"a": (0.0, 4.0, 180.0, 52.0), "b": (0.0, 56.0, 180.0, 40.0), "c": (0.0, 97.5, 180.0, 38.0)}   # D4: b at 56
LA = {"top": 14.0, "h": 31.5, "x": [12.5, 67.5, 130.0], "w": 45.0, "leg1": 4.4, "leg2": 7.6, "ms": 3.0, "mew": 0.5,
      "front_lw": 0.9, "psf_lw": 0.6, "lab_fs": 6.0, "ms_off": 2.1, "minor_tick": 0.55}
LB = {"left": 12.5, "w": 23.0, "gap": 3.0, "mod_gap": 12.0, "top": 64.4, "h": 24.0, "hdr": 60.6, "leg": 56.0,
      "ms": 2.6, "mew": 0.5, "off": 0.13, "elw": 0.6}
LC = {"left1": 15.0, "left2": 104.0, "w": 62.0, "top": 104.0, "h": 25.0, "ms": 3.0, "lw": 0.9, "xlim": (1.4, 8.6),
      "xlab_gap": 4.4}            # D1: ticks per sub-panel at its own data (set in panel_c); limits and scale shared
TICKS_A = (5, 10, 20, 30, 50, 100)          # Fig 6a facets 1-2 log-axis tick set (1-2-3-5)
LAB = {"pad": 0.35, "mk": 0.8, "dists": (1.2, 1.7, 2.3, 3.0, 3.8, 4.7, 5.7, 6.8, 8.0, 9.5, 11.0), "n_dir": 24,
       "passes": 4, "leader_min": 1.45}
NORM_ORDER = ["correlation (M1)", "full", "diagonal", "none"]
NORM_METHOD = {"correlation (M1)": "M1", "full": "M2", "diagonal": "M2d", "none": "M2e"}
MARKER = {"M1": "o", "M2": "s", "M2d": "^", "M2e": "v"}            # FIG_SPEC §2, S1-A1 MJ1 (facets 1-2 key block)
FAMILY_COLOUR = {"M1": FL.COLOURS["M1"], "crossnobis": FL.COLOURS["XN"]}
SITE_LS = {"HG": "-", "STG": (0, (3.0, 1.6))}
EXPB_SITES = ["HG", "STG", "IFG"]
EXPB_MODS = ["MEG", "EEG", "JOINT"]
Q2F = {m: FL.SIM / f"q2_pareto_{m}.json" for m in ("meg", "eeg")}
D9 = FL.V / "sim" / "q1_v4" / "results" / "D9_psf.json"
D2 = FL.V / "sim" / "q1_v4" / "results" / "D2_criteria.json"
EXPB = FL.V / "sim" / "q2mod" / "results" / "expB_physics.json"
GS_P = FL.GROUP / "group_sensor.json"
C0 = FL.V / "real" / "results" / "C0_inventory.json"  # m14: C0 unchanged (frozen tree)
P6 = FL.PANELS / "Fig6"


def qp(m, *path):
    return FL.num_key(f"results_remote/sim/q2_pareto_{m}.json", list(path))


def site_marker_kw(site, c):
    if site == "HG":
        return {"mfc": c, "mec": c}
    if site == "STG":
        return {"mfc": "white", "mec": c}
    return {"mfc": c, "mec": c, "fillstyle": "left", "markerfacecoloralt": "white"}       # IFG: left half filled


# ------------------------------------------------------------------------------------------------------------------
# radius labels: greedy placement in mm around each M1 front point (no overlap with other labels, markers, frame)
# ------------------------------------------------------------------------------------------------------------------
def place_labels(fig, ax, pts, labels, obstacles_xy, segments_xy):
    """Radius labels for every M1 front point (lead ruling F10): each label is placed in free space around its point
    (polar candidates up to LAB dists mm, LAB n_dir directions), minimising overlaps with the other labels (hard),
    with every marker of the facet, with the front and point-spread lines, leader crossings and distance; a greedy
    pass (most crowded first) is followed by LAB passes re-placement rounds. A thin leader joins the label to its
    marker when the label sits more than LAB leader_min mm from the point. Positions in mm."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px_mm = fig.dpi / FL.STYLE["mm_per_inch"]
    to_mm = lambda xy: np.asarray(ax.transData.transform(xy)) / px_mm  # noqa: E731
    bb = ax.get_window_extent(r)
    ax_box = (bb.x0 / px_mm + 0.3, bb.y0 / px_mm + 0.3, bb.x1 / px_mm - 0.3, bb.y1 / px_mm - 0.3)
    obs = [to_mm(o) for o in obstacles_xy]
    segs = [(to_mm(a), to_mm(b)) for a, b in segments_xy]
    P = [to_mm(q) for q in pts]
    mk, pad = LAB["mk"], LAB["pad"]
    texts, size = [], []
    for lab in labels:
        t = ax.text(0, 0, lab, fontsize=LA["lab_fs"], color=FL.STYLE["ink2"], ha="center", va="center", zorder=6)
        e = t.get_window_extent(r)
        texts.append(t)
        size.append((e.width / px_mm, e.height / px_mm))
    angs = np.linspace(0, 2 * np.pi, LAB["n_dir"], endpoint=False)
    cand = []
    for k, (p, (tw, th)) in enumerate(zip(P, size)):
        cs = []
        for d in LAB["dists"]:
            for a in angs:
                ux, uy = np.cos(a), np.sin(a)
                cx, cy = p[0] + ux * (d + tw / 2 * abs(ux)), p[1] + uy * (d + th / 2 * abs(uy))
                cs.append((d, (cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2)))
        cand.append(cs)

    def leader(k, box):
        p = P[k]
        q = np.array([np.clip(p[0], box[0], box[2]), np.clip(p[1], box[1], box[3])])
        return p, q

    def crosses(a, b, c, d):
        def o(p, q, r_):
            return np.sign((q[0] - p[0]) * (r_[1] - p[1]) - (q[1] - p[1]) * (r_[0] - p[0]))
        return o(a, b, c) != o(a, b, d) and o(c, d, a) != o(c, d, b)

    def seg_box(a, b, box, n=12):
        ts = np.linspace(0, 1, n)
        xs, ys = a[0] + (b[0] - a[0]) * ts, a[1] + (b[1] - a[1]) * ts
        return bool(np.any((xs > box[0]) & (xs < box[2]) & (ys > box[1]) & (ys < box[3])))

    def cost(k, d, box, placed):
        if box[0] < ax_box[0] or box[2] > ax_box[2] or box[1] < ax_box[1] or box[3] > ax_box[3]:
            return 1e9
        c = d
        padded = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        a0, a1 = leader(k, box)
        for j, (dj, bj) in placed.items():
            if j == k:
                continue
            c += 1e5 * ov(padded, bj)
            b0, b1 = leader(j, bj)
            if d > LAB["leader_min"] and dj > LAB["leader_min"] and crosses(a0, a1, b0, b1):
                c += 800
            if d > LAB["leader_min"] and seg_box(a0, a1, bj):
                c += 5e3
        for o in obs:
            c += 3e3 * ov(padded, (o[0] - mk, o[1] - mk, o[0] + mk, o[1] + mk))
        for sa, sb in segs:
            if seg_box(sa, sb, box, 24):
                c += 60
        return c

    order = sorted(range(len(P)), key=lambda k: -sum(np.hypot(*(P[k] - q)) < 4.0 for q in P))
    placed = {}
    for k in order:
        placed[k] = min(cand[k], key=lambda dc: cost(k, dc[0], dc[1], placed))
    for _ in range(LAB["passes"]):
        for k in order:
            placed[k] = min(cand[k], key=lambda dc: cost(k, dc[0], dc[1], placed))
    out = []
    for k in range(len(P)):
        d, box = placed[k]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        texts[k].set_position(ax.transData.inverted().transform((cx * px_mm, cy * px_mm)))
        if d > LAB["leader_min"]:
            p, q = leader(k, box)
            v = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            a = p + v * 0.75                       # from the marker edge
            b = q - v * 0.15                       # to just short of the label box
            A = ax.transData.inverted().transform(a * px_mm)
            B = ax.transData.inverted().transform(b * px_mm)
            ax.plot([A[0], B[0]], [A[1], B[1]], color=FL.STYLE["ink2"], lw=FL.STYLE["lw_min"], zorder=5)
        clear = min([np.inf] + [max(bj[0] - box[2], box[0] - bj[2], bj[1] - box[3], box[1] - bj[3])
                                for j, (_, bj) in placed.items() if j != k])
        out.append({"label": labels[k], "offset_mm": round(float(d), 2), "leader": bool(d > LAB["leader_min"]),
                    "score": round(float(cost(k, d, box, placed)), 3), "min_gap_to_other_labels_mm": round(float(clear), 3),
                    "box_mm": [round(float(v), 2) for v in box]})
    return out


def ov(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def panel_a12(fig, F, Q, d9, sc, heads):
    sites = sc["q2"]["sites"]
    out = {}
    for fi, m in enumerate(("meg", "eeg")):
        q = Q[m]
        ax = FL.axes_mm(fig, LA["x"][fi], LA["top"], LA["w"], LA["h"])
        ax.set_xscale("log")
        # point spread (D9): 6-patch range span + HG_15 (solid) / STG_15 (dashed)
        psf = d9["table"]["psf"][m]
        six = {}
        for s in ("HG", "STG", "IFG"):
            for r_ in (5, 15):
                v = psf[f"{s}_{r_}"]["sd_halfmax_mm"]
                six[f"{s}_{r_}"] = v
                F.key("a", "6-patch point-spread value", v, f"q1v4.D9.table.psf.{m}.{s}_{r_}.sd_halfmax_mm")
        lo, hi = min(six.values()), max(six.values())
        vfile = P6 / "fig6a.values.json"
        F.nk("a", "span start", lo, vfile, f"psf_range/{m}/min", derivation=f"min of q1v4.D9.table.psf.{m}.<site>_<5|15>"
             ".sd_halfmax_mm over the 6 patches")
        F.nk("a", "span end", hi, vfile, f"psf_range/{m}/max", derivation=f"max of q1v4.D9.table.psf.{m}.<site>_<5|15>"
             ".sd_halfmax_mm over the 6 patches")
        ax.axvspan(lo, hi, color=FL.STYLE["span"], lw=0, zorder=0)
        for s in sites:
            ax.axvline(six[f"{s}_15"], color=FL.COLOURS["PSF"], lw=LA["psf_lw"], ls=SITE_LS[s], zorder=1)
        pts_all, n_none = [], 0
        fronts, labels, segs_data = {}, [], []
        for site in sites:
            for fam in ("M1", "crossnobis"):
                st = q["fronts"][f"{site}|{fam}"]["settings"]
                for i, s in enumerate(st):
                    x, y = s["sd_median_detected"], s["fidelity_model_mean"]
                    if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
                        n_none += 1
                        continue
                    meth = NORM_METHOD[s["normalisation"]]
                    c = FL.COLOURS[meth]
                    ax.plot(x, y, ls="none", marker=MARKER[meth], ms=LA["ms"] if s["on_front"] else LA["ms_off"],
                            mew=LA["mew"], zorder=3 if s["on_front"] else 2, **site_marker_kw(site, c))
                    F.key("a", "point x", x, qp(m, "fronts", f"{site}|{fam}", "settings", i, "sd_median_detected"))
                    F.key("a", "point y", y, qp(m, "fronts", f"{site}|{fam}", "settings", i, "fidelity_model_mean"))
                    pts_all.append((x, y))
                fr = sorted([(i, s) for i, s in enumerate(st) if s["on_front"] and s["sd_median_detected"] is not None
                             and np.isfinite(s["sd_median_detected"])], key=lambda t: t[1]["sd_median_detected"])
                fx_ = [s["sd_median_detected"] for _, s in fr]
                fy_ = [s["fidelity_model_mean"] for _, s in fr]
                ax.plot(fx_, fy_, color=FAMILY_COLOUR[fam], lw=LA["front_lw"], ls=SITE_LS[site], zorder=2.5)
                segs_data += [((fx_[j], fy_[j]), (fx_[j + 1], fy_[j + 1])) for j in range(len(fx_) - 1)]
                fronts[f"{site}|{fam}"] = [{"index": i, "covariance": s["covariance"], "radius_mm": s["radius_mm"],
                                            "normalisation": s["normalisation"], "sd_median_detected":
                                            s["sd_median_detected"], "fidelity_model_mean": s["fidelity_model_mean"],
                                            "bootstrap_front_frequency": s["bootstrap_front_frequency"],
                                            "n_detected": s["n_detected"]} for i, s in fr]
                if fam == "M1":
                    for i, s in fr:
                        labels.append((s["sd_median_detected"], s["fidelity_model_mean"], f"{s['radius_mm']:g}",
                                       qp(m, "fronts", f"{site}|{fam}", "settings", i, "radius_mm"), s["radius_mm"]))
        xs = np.array([p[0] for p in pts_all] + [lo, hi])
        ys = np.array([p[1] for p in pts_all])
        # x range: the data +-12 % (log), extended to the next tick of TICKS_A above the data (F10: EEG gains the
        # '100' tick, so both facets carry the MEG tick set wherever the data reach)
        nxt = [t for t in TICKS_A if t >= xs.max()]
        ax.set_xlim(xs.min() / 1.12, max(xs.max() * 1.12, (min(nxt) * 1.04) if nxt else 0))
        yr = ys.max() - ys.min()
        ax.set_ylim(ys.min() - 0.06 * yr, ys.max() + 0.10 * yr)
        # log x (lead ruling 2026-12-09): labelled 1-2-3-5 ticks as plain numbers, unlabelled minor ticks at every
        # integer x 10^k, and the axis legend says 'log scale'
        ticks = [t for t in TICKS_A if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(1, 10)), numticks=40))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", width=FL.STYLE["lw_axis"], length=FL.STYLE["tick_len"] * LA["minor_tick"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel("spatial spread, SD (mm), log scale", labelpad=1.0)
        if fi == 0:
            ax.set_ylabel("RDM fidelity (Spearman ρ)", labelpad=1.5)
        FL.clean(ax)
        ax.set_title(m.upper(), fontsize=FL.STYLE["fs_label"], pad=2.0)
        yl = ax.get_ylim()
        for s_ in sites:
            segs_data.append(((six[f"{s_}_15"], yl[0]), (six[f"{s_}_15"], yl[1])))
        lab_out = place_labels(fig, ax, [(a, b) for a, b, *_ in labels], [t[2] for t in labels], pts_all, segs_data)
        for (_, _, txt, k, v) in labels:
            F.key("a", f"radius label {txt}", v, k)
        out[m] = {"fronts": fronts, "n_not_plotted_no_detection": n_none, "psf_lines": {s: six[f"{s}_15"] for s in sites},
                  "psf_range_6_patches": [lo, hi], "radius_labels": lab_out, "x_scale": "log",
                  "x_ticks": ticks, "x_limits": [float(v) for v in ax.get_xlim()]}
        F.key("a", "head count (legend/caption)", heads[m], f"q1v4.design.n_heads.{m}")
    return out


def panel_a3(fig, F, eb):
    ax = FL.axes_mm(fig, LA["x"][2], LA["top"], LA["w"], LA["h"])
    heads = list(eb["heads"].keys())
    pts = {}
    for h in heads:
        for s in EXPB_SITES:
            for mod in EXPB_MODS:
                e = eb["heads"][h]["sites"][s]["psf_prediction_inversion_forward"][mod]
                x, y = e["sd_halfmax_mm"], e["ple_eu_mm"]
                c = FL.MOD[mod]
                ax.plot(x, y, ls="none", marker=FL.MOD_MARKER[mod], ms=LA["ms"] if mod != "JOINT" else LA["ms"] * 0.85,
                        mew=LA["mew"], zorder=3, **site_marker_kw(s, c))
                base = f"expB.head.{h}.sites.{s}.psf_prediction_inversion_forward.{mod}"
                F.key("a", "Exp B x", x, f"{base}.sd_halfmax_mm")
                F.key("a", "Exp B y", y, f"{base}.ple_eu_mm")
                pts[f"{h}|{s}|{mod}"] = [x, y]
    assert len(pts) == 36
    ys = np.array([v[1] for v in pts.values()])
    xs = np.array([v[0] for v in pts.values()])
    ax.set_ylim(-1.0, ys.max() + 2.0)            # y floor -1 mm (S1-A1 MJ1)
    ax.set_xlim(xs.min() - 1.5, xs.max() + 1.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
    ax.set_xlabel("half-maximum SD (mm), noise-free", labelpad=1.0)
    ax.set_ylabel("peak error (mm), noise-free", labelpad=1.5)
    ax.set_title("Exp B", fontsize=FL.STYLE["fs_label"], pad=2.0)
    FL.clean(ax)
    nh = len(heads)
    F.key("a", "head count (legend/caption)", nh, "expB.n_heads")
    lh = eb["hemisphere_lh_fsaverage"]
    for mod in EXPB_MODS:
        for st in ("median", "p10", "p90"):
            F.key("a", "left-hemisphere SD (legend/caption)", lh[f"{mod}|sd_halfmax_mm"][st],
                  f"expB.lh.{mod}.sd_halfmax_mm.{st}")
    return {"points": pts, "heads": heads, "lh_sd_halfmax_mm": {mod: lh[f"{mod}|sd_halfmax_mm"] for mod in EXPB_MODS},
            "y_floor_mm": -1.0}


def legends_a(fig, sc):
    grey = FL.STYLE["ink2"]
    r15 = int(sc["q2"]["radius_mm"])
    h1 = [Line2D([], [], ls="none", marker=MARKER[k], ms=LA["ms"], mfc=FL.COLOURS[k], mec=FL.COLOURS[k], mew=LA["mew"])
          for k in ("M1", "M2", "M2d", "M2e")]
    l1 = ["M1", "M2", "M2d", "M2e"]
    h1 += [Line2D([], [], ls="-", lw=LA["front_lw"], color=grey, marker="o", ms=LA["ms"], mfc=grey, mec=grey),
           Line2D([], [], ls=SITE_LS["STG"], lw=LA["front_lw"], color=grey, marker="o", ms=LA["ms"], mfc="white",
                  mec=grey)]
    l1 += [f"HG-{r15}", f"STG-{r15}"]
    fig.legend(handles=h1, labels=l1, loc="upper left", ncol=len(h1), frameon=False, fontsize=FL.STYLE["fs_tick"],
               handlelength=2.0, handletextpad=0.4, columnspacing=1.2, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(LA["x"][0] / W, 1 - LA["leg1"] / H))
    h2 = [Line2D([], [], color=FAMILY_COLOUR["M1"], lw=LA["front_lw"]),
          Line2D([], [], color=FAMILY_COLOUR["crossnobis"], lw=LA["front_lw"]),
          Line2D([], [], color=FL.COLOURS["PSF"], lw=LA["psf_lw"]),
          Patch(fc=FL.STYLE["span"], lw=0)]
    l2 = ["M1 front", "crossnobis front", FL.NAMES["PSF"], "point spread, 6 patches"]
    fig.legend(handles=h2, labels=l2, loc="upper left", ncol=len(h2), frameon=False, fontsize=FL.STYLE["fs_tick"],
               handlelength=2.0, handletextpad=0.4, columnspacing=1.2, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(LA["x"][0] / W, 1 - LA["leg2"] / H))
    h3 = [Line2D([], [], ls="none", marker=FL.MOD_MARKER[k], ms=LA["ms"] if k != "JOINT" else LA["ms"] * 0.85,
                 mfc=FL.MOD[k], mec=FL.MOD[k], mew=LA["mew"]) for k in EXPB_MODS]
    l3 = [FL.MOD_LABEL[k] for k in EXPB_MODS]
    fig.legend(handles=h3, labels=l3, loc="upper left", ncol=3, frameon=False, fontsize=FL.STYLE["fs_tick"],
               handlelength=1.0, handletextpad=0.4, columnspacing=1.2, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(LA["x"][2] / W, 1 - LA["leg1"] / H))
    h4 = [Line2D([], [], ls="none", marker="o", ms=LA["ms"], mew=LA["mew"], **site_marker_kw(s, grey))
          for s in EXPB_SITES]
    fig.legend(handles=h4, labels=EXPB_SITES, loc="upper left", ncol=3, frameon=False, fontsize=FL.STYLE["fs_tick"],
               handlelength=1.0, handletextpad=0.4, columnspacing=1.2, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(LA["x"][2] / W, 1 - LA["leg2"] / H))


def panel_b(fig, F, Q, sc):
    sites = sc["q2"]["sites"]
    covs = sc["q2"]["covariances"]
    factors = [("normalisation", "normalisation"), ("radius_mm", "searchlight radius (mm)"),
               ("covariance", "noise covariance")]
    out = {}
    for mi, m in enumerate(("meg", "eeg")):
        q = Q[m]
        bx = LB["left"] + mi * (3 * (LB["w"] + LB["gap"]) + LB["mod_gap"])
        FL.ftext(fig, bx, LB["hdr"], m.upper(), ha="left", va="bottom", fontsize=FL.STYLE["fs_label"],
                 fontweight="bold")
        axs = []
        for fi, (fac, flab) in enumerate(factors):
            ax = FL.axes_mm(fig, bx + fi * (LB["w"] + LB["gap"]), LB["top"], LB["w"], LB["h"])
            axs.append(ax)
            fams = ["crossnobis"] if fac == "normalisation" else ["M1", "crossnobis"]
            ref = q["fronts"][f"{sites[0]}|crossnobis"]["main_effects"][fac]
            if fac == "radius_mm":
                levels = sorted(ref.keys(), key=float)
                ticklabs = [f"{float(v):g}" for v in levels]
            elif fac == "covariance":
                levels = [c for c in covs if c in ref]
                ticklabs = [c[:3] for c in levels]
            else:
                levels = [n for n in NORM_ORDER if n in ref]
                ticklabs = [NORM_METHOD[n] for n in levels]
            series = [(s, f) for s in sites for f in fams]
            offs = (np.arange(len(series)) - (len(series) - 1) / 2) * LB["off"]
            for k, (site, fam) in enumerate(series):
                me = q["fronts"][f"{site}|{fam}"]["main_effects"][fac]
                xs, ys = [], []
                for li, lev in enumerate(levels):
                    e = me[lev]["fidelity_model"]
                    if e["mean"] is None:
                        continue
                    if fac == "normalisation":
                        meth = NORM_METHOD[lev]
                        c, mk = FL.COLOURS[meth], MARKER[meth]
                    else:
                        c, mk = FAMILY_COLOUR[fam], "o"
                    xv = li + offs[k]
                    ax.errorbar(xv, e["mean"], yerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]],
                                fmt=mk, ms=LB["ms"], color=c, mfc=c if site == "HG" else "white", mec=c,
                                mew=LB["mew"], elinewidth=LB["elw"], capsize=0)
                    for f, v in (("mean", e["mean"]), ("ci95/0", e["ci95"][0]), ("ci95/1", e["ci95"][1])):
                        F.key("b", f"marginal {f}", v, qp(m, "fronts", f"{site}|{fam}", "main_effects", fac, lev,
                                                          "fidelity_model", *f.split("/")))
                    xs.append(xv)
                    ys.append(e["mean"])
                    out[f"{m}|{site}|{fam}|{fac}|{lev}"] = e
                if fac == "radius_mm":
                    ax.plot(xs, ys, color=FAMILY_COLOUR[fam], lw=FL.STYLE["lw_thin"], ls=SITE_LS[site], zorder=0)
            ax.set_xticks(range(len(levels)), labels=ticklabs)
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_xlabel(flab, labelpad=1.0)
            if fi == 0:
                ax.set_ylabel("RDM fidelity (ρ)", labelpad=1.5)
            FL.clean(ax)
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
        for k, a in enumerate(axs):
            a.set_ylim(lo, hi)
            a.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if k:
                a.tick_params(labelleft=False)
    grey = FL.STYLE["ink2"]
    r15 = int(sc["q2"]["radius_mm"])
    hl = [Line2D([], [], ls="none", marker="o", ms=LB["ms"], mfc=grey, mec=grey, mew=LB["mew"]),
          Line2D([], [], ls="none", marker="o", ms=LB["ms"], mfc="white", mec=grey, mew=LB["mew"]),
          Line2D([], [], color=FAMILY_COLOUR["M1"], marker="o", ms=LB["ms"], lw=FL.STYLE["lw_thin"]),
          Line2D([], [], color=FAMILY_COLOUR["crossnobis"], marker="o", ms=LB["ms"], lw=FL.STYLE["lw_thin"])]
    ll = [f"HG-{r15}", f"STG-{r15}", "M1", "crossnobis, pooled over normalisation"]
    fig.legend(handles=hl, labels=ll, loc="upper left", ncol=4, frameon=False, fontsize=FL.STYLE["fs_tick"],
               handlelength=1.6, handletextpad=0.4, columnspacing=1.4, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(LB["left"] / W, 1 - LB["leg"] / H))
    return out


def panel_c(fig, F, d2, gs, c0, scfg):
    ax1 = FL.axes_mm(fig, LC["left1"], LC["top"], LC["w"], LC["h"])     # left: simulation
    ax2 = FL.axes_mm(fig, LC["left2"], LC["top"], LC["w"], LC["h"])     # right: story
    vfile = P6 / "fig6c.values.json"
    reps = {"M1": scfg["design"]["n_reps_main"], "M1rep2": scfg["design"]["n_reps_variant"]}
    assert reps == {"M1": 8, "M1rep2": 2}
    F.nk("c", "8 (x position, tick)", reps["M1"], vfile, "sim_reps/M1", derivation="sim/code/sim_config.json design/"
         "n_reps_main (no registry key)")
    F.nk("c", "2 (x position, tick)", reps["M1rep2"], vfile, "sim_reps/M1rep2", derivation="sim/code/sim_config.json design/"
         "n_reps_variant (no registry key)")
    sim = {}
    for mod, MOD in (("meg", "MEG"), ("eeg", "EEG")):
        xs, ys = [], []
        for arm in ("M1rep2", "M1"):
            e = d2["table"][mod]["E2"][arm]
            assert e["n"] == 600
            xs.append(reps[arm])
            ys.append(e["preset"])
            F.key("c", "detections (preset)", e["preset"], f"q1v4.D2.table.{mod}.E2.{arm}.preset")
            F.key("c", "of 600", e["n"], f"q1v4.D2.table.{mod}.E2.{arm}.n")
        c = FL.MOD[MOD]
        ax1.plot(xs, ys, color=c, lw=LC["lw"], ls=FL.MOD_LS[MOD], marker=FL.MOD_MARKER[MOD], ms=LC["ms"], mfc=c, mec=c,
                 zorder=3)
        ax1.text(xs[-1] + 0.25, ys[-1], MOD, ha="left", va="center", fontsize=FL.STYLE["fs_tick"], color=c)
        sim[MOD] = dict(zip(("2", "8"), ys))
    ax1.set_ylim(0, 330)
    ax1.set_yticks([0, 100, 200, 300])
    ax1.set_ylabel("detections (preset),\nof 600", labelpad=1.5)

    # story: repetition curve (keys: QD rep_*; recomputed here from group_sensor.json)
    rc = gs["repetition_curve"]
    kmap = sorted({k for v in rc["k_used_per_subject"].values() for k in v if k > 0})
    assert kmap == [2, 4, 8]
    F.key("c", "2 (tick)", kmap[0], f"num:{FL.QD_REL}:values/rep_k_lo/value", note="recomputed from k_used_per_subject")
    F.key("c", "4 (tick)", kmap[1], f"num:{FL.QD_REL}:values/rep_k_mid/value", note="recomputed from k_used_per_subject")
    subs8 = rc["H1/k8"]["subjects"]
    rlo = min(c0["members"][s]["v3_single_playback"]["reps_per_word_meg"]["min"] for s in subs8)
    rhi = max(c0["members"][s]["v3_single_playback"]["reps_per_word_meg"]["max"] for s in subs8)
    assert (rlo, rhi) == (7, 8)
    F.key("c", "7 (story tick label 7–8, at 7.5; caption: all retained, 7-8 per word)", rlo, f"num:{FL.QD_REL}:values/rep_all_retained_min/value",
          note="recomputed from C0_inventory reps_per_word_meg over the H1/k8 subjects (v3 Fig 4c rule)")
    F.key("c", "8 (story tick label 7–8, at 7.5; caption: all retained, 7-8 per word)", rhi, f"num:{FL.QD_REL}:values/rep_all_retained_max/value",
          note="recomputed from C0_inventory reps_per_word_meg over the H1/k8 subjects (v3 Fig 4c rule)")
    story = []
    for k, xpos, qn in ((2, 2.0, "lo"), (4, 4.0, "mid"), (8, (rlo + rhi) / 2, "all")):
        e = rc[f"H1/k{k}"]
        story.append((xpos, e["mean_effect"], e["n"]))
        F.key("c", "A1 partial rho", e["mean_effect"], f"num:{FL.QD_REL}:values/rep_h1_{qn}_mean/value")
        F.key("c", f"N = {e['n']}", e["n"], f"num:{FL.QD_REL}:values/rep_h1_{qn}_n/value")
        assert e["n_draws"] == 20
    F.key("c", "draws (caption)", rc["H1/k2"]["n_draws"], f"num:{FL.QD_REL}:values/rep_n_draws/value")
    c = FL.MOD["MEG"]
    ax2.plot([s[0] for s in story], [s[1] for s in story], color=c, lw=LC["lw"], marker=FL.MOD_MARKER["MEG"],
             ms=LC["ms"], mfc=c, mec=c, zorder=3)
    for xpos, y, n in story:
        ax2.text(xpos, y + 0.0035, f"N = {n}", ha="center", va="bottom", fontsize=FL.STYLE["fs_tick"],
                 color=FL.STYLE["ink2"])
    ax2.text(story[-1][0] + 0.45, story[-1][1], "gradiometers", ha="left", va="center", fontsize=FL.STYLE["fs_tick"],
             color=c)
    ax2.set_ylim(0, 0.04)
    ax2.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.set_ylabel("A1 partial ρ (H1)", labelpad=1.5)
    # D1: same x limits (so the same 8.6 mm per unit) on both sub-panels; each sub-panel ticked at its own data
    ticks = {"simulation": ([reps["M1rep2"], reps["M1"]], [f"{reps['M1rep2']}", f"{reps['M1']}"]),
             "story": ([kmap[0], kmap[1], (rlo + rhi) / 2], [f"{kmap[0]}", f"{kmap[1]}", f"{rlo}–{rhi}"])}
    for a, tk in ((ax1, ticks["simulation"]), (ax2, ticks["story"])):
        a.set_xlim(*LC["xlim"])
        a.set_xticks(tk[0], labels=tk[1])
        FL.clean(a)
    mm_per_unit = LC["w"] / (LC["xlim"][1] - LC["xlim"][0])
    FL.ftext(fig, (LC["left1"] + LC["left2"] + LC["w"]) / 2, LC["top"] + LC["h"] + LC["xlab_gap"],
             "repetitions (simulation) / playbacks per word (story)", ha="center", va="top",
             fontsize=FL.STYLE["fs_label"])
    FL.save_values(vfile, {"panel": "Fig6c", "sim_reps": reps, "sim_reps_source": "sim/code/sim_config.json",
                           "simulation_preset": sim, "story": [{"x": s[0], "mean_effect": s[1], "n": s[2]} for s in story],
                           "story_last_point": {"x": story[-1][0], "playbacks_per_word": [rlo, rhi]},
                           "x_axis": {"limits": list(LC["xlim"]), "mm_per_unit": round(mm_per_unit, 3),
                                      "ticks": {k: {"at": v[0], "labels": v[1]} for k, v in ticks.items()},
                                      "shared_label": True}})
    return {"simulation": sim, "story": story,
            "x_axis": {"limits": list(LC["xlim"]), "mm_per_unit": round(mm_per_unit, 3),
                       "ticks": {k: {"at": v[0], "labels": v[1]} for k, v in ticks.items()},
                       "tick_rule": "lead D1 (CHK-FIG delta): each sub-panel ticked at its own data; limits shared"}}


def main():
    F = FL.Fig4(STEM, __file__, {"a": "Sc", "b": "I", "c": "L"})
    scfg = F.json(FL.SIM_CONFIG)
    Q = {m: F.json(Q2F[m]) for m in ("meg", "eeg")}
    for m in Q:
        assert not Q[m]["test_mode"]
    d9 = F.json(D9)
    eb = F.json(EXPB)
    d2 = F.json(D2)
    gs = F.json(GS_P)
    c0 = F.json(C0)
    heads = FL.q1_heads(F)
    fig = FL.figure(W, H)
    a12 = panel_a12(fig, F, Q, d9, scfg, heads)
    a3 = panel_a3(fig, F, eb)
    legends_a(fig, scfg)
    FL.save_values(P6 / "fig6a.values.json", {"panel": "Fig6a", "psf_range": {m: {"min": a12[m]["psf_range_6_patches"][0],
                   "max": a12[m]["psf_range_6_patches"][1]} for m in a12}, "facets_1_2": a12, "facet_3": a3})
    F.panel("a", family="Sc", plotted="Facets MEG and EEG: each Q2 setting (noise covariance x searchlight radius x "
            "within-searchlight normalisation) as one point, x = median spatial spread (SD, mm; log scale) over "
            "detected realisations, y = mean RDM fidelity (Spearman rho with the model RDM) over realisations; mixed "
            "code, E2, HG-15 and STG-15 patches, MNE, 25 realisations; marker and colour = normalisation (M1, M2, M2d, "
            "M2e), fill = site (filled HG, open STG); lines = Pareto front per site (solid HG, dashed STG) and family "
            "(M1; crossnobis pooled over normalisation); vertical lines = noise-free point spread (half-maximum SD) of "
            "the HG-15 (solid) and STG-15 (dashed) patch, grey span = its range over the 6 patches; numbers = "
            "searchlight radius (mm) of each M1 front point. Facets 1-2 are read within modality. Facet Exp B: "
            "noise-free point spread of each head's HG, STG and IFG patch (inversion forward), x = half-maximum SD, "
            "y = peak error, MEG, EEG and JOINT (MEG+EEG); the modality contrast is read in this facet.",
            facets_1_2=a12, facet_3=a3, head_counts={"meg": heads["meg"], "eeg": heads["eeg"], "expB": len(eb["heads"])},
            shape_rule="each marker shape is defined per facet: facets 1-2 normalisation, facet 3 modality (S1-A1 MJ1)")
    b_out = panel_b(fig, F, Q, scfg)
    F.panel("b", family="I", plotted="Marginal means (markers) and 95 % bootstrap CIs over realisations (bars) of RDM "
            "fidelity per level of each Q2 factor, averaged over the other factors, per site (filled HG, open STG) and "
            "family; normalisation column: crossnobis only, colour and marker per normalisation (M2, M2d, M2e); "
            "radius and covariance columns: M1 (blue) and crossnobis pooled over normalisation (near-black); y shared "
            "within a modality.", definition=Q["meg"]["main_effects_definition"], values=b_out)
    c_out = panel_c(fig, F, d2, gs, c0, scfg)
    thr = {m: F.json(FL.SIM / f"thresholds_{m}.json") for m in ("meg", "eeg")}
    for mod in ("meg", "eeg"):
        fv = thr[mod]["fwer_validation"]["MNE|M1rep2|20"]
        vals = {"fwer": fv["fwer"], "n_exceed": fv["n_exceed"], "ci_lo": fv["ci95_clopper_pearson"][0],
                "ci_hi": fv["ci95_clopper_pearson"][1], "round": fv["round"], "gated": fv["gated"],
                "n": thr[mod]["n_validation"]}
        blk, nfiles = FL.block_text(thr[mod], fv["round"])
        assert nfiles == vals["n"]
        vals["block"] = blk
        for f, v in vals.items():
            F.key("c", "legend (caption)", v, f"q1v4.fwer.{mod}.MNE.M1rep2.20.{f}")
        c_out[f"fwer_{mod}"] = vals
    F.panel("c", family="L", plotted="Left: true detections (preset) of 600 maps, correlation RSA (M1), middle amplitude "
            "(E2), MNE, at 2 and 8 repetitions, MEG and EEG. Right: group-mean A1 partial rho (H1, gradiometers, "
            "crossnobis) with k playbacks per word drawn at random (mean over 20 draws) at k = 2 and 4 and with all "
            "retained playbacks (7-8 per word; plotted at 7.5, tick label 7–8), N per point printed. Left and right "
            "sub-panels side by side with the same x limits and scale and one shared x label; each sub-panel is "
            "ticked at its own data (left 2 and 8 repetitions; right 2, 4 and 7–8 playbacks per word); no error bars "
            "(only p per draw is stored).", **c_out)
    for k, b in BOX.items():
        FL.letter4(fig, b[0], b[1], k)
    F.facts["boxes_mm"] = BOX
    F.facts["letter_zone_violations"] = FL.zone_check(fig, BOX)
    F.save(fig)


if __name__ == "__main__":
    main()
