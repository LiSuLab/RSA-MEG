"""fig2.py -- EXEC-FIGD v4 Fig 2 (180 x 170 mm). FIG_SPEC_V4 r1 §3 Fig 2 + S1 alignment (m2, m5).
Derived from v3 figures/code/fig2.py (md5 a005cf2d...): panel a and the v3 panel c (now 2e) code are reused.
Letters in reading order (lead ruling on CHK-FIG part B F5, 2026-12-09); the package names are unchanged.
  a M  generator output, four codes (v3 2a data and code)                      box (0, 4) 180 x 40
  b C  four-way outcome (preset), MEG, E2, 5 maps x 4 codes, of 150 (q1v4 D1)   box (0, 44.5) 90 x 56
  c A  EXEC-FIG package Fig2e via draw_spec (MEG example maps)                 box (92, 44.5) 88 x 64
  d Sc per-cell true detections, M1 vs U1, preset | 10 mm strongest-peak (D3)  box (0, 104.5) 88 x 60
  e D  paired peak-error differences vs U1 (v3 2c content; names updated)      box (92, 112.5) 88 x 52
Lead D5 (CHK-FIG delta): rows b-e moved up by BAND_SHIFT so the a / b white band (was 7.9 mm) is <= 5 mm.
"""
import colorsys
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "Fig2"
W, H = 180.0, 170.0
BAND_SHIFT = 3.5   # mm, lead D5: rows b-e up; every element of b-e is placed relative to its box
BOX = {"a": (0.0, 4.0, 180.0, 40.0), "b": (0.0, 48.0 - BAND_SHIFT, 90.0, 56.0), "c": (92.0, 48.0 - BAND_SHIFT, 88.0, 64.0),
       "d": (0.0, 108.0 - BAND_SHIFT, 88.0, 60.0), "e": (92.0, 116.0 - BAND_SHIFT, 88.0, 52.0)}
PKG_C = "Fig2e"   # EXEC-FIG package name (unchanged) composed as panel c
L = {"a_title_y": 4.2, "a_map_top": 7.2, "a_map_h": 21.0, "a_strip_gap": 1.2, "a_strip_h": 2.4, "a_xlab_gap": 0.8,
     "a_lab_dx": 1.0, "a_cb_top": 33.2, "a_cb_h": 1.3, "a_cb_inset": 3.0, "b_left": 14.0, "b_w": 37.5, "b_gap": 4.6,
     "tint": 0.38, "bar_w": 0.8, "swarm_bin_mm": 2.5, "swarm_dx": 0.07, "col_half": 0.36, "ms": 2.6, "ms_edge": 0.6,
     "ring_lw": 1.0, "open_lw": 0.8}
# Fig 2e open dots (lead ruling 2026-12-09, after CHK-FIG part B): edge = the method hue darkened in HLS lightness by
# l_step until its WCAG contrast against white reaches min_contrast; filled IFG-15 dots keep the palette colour
OPEN_EDGE = {"min_contrast": 3.0, "margin": 0.05, "l_step": 0.01}   # margin: rounding between WCAG calculators
CLIP_PCT = 99.0
CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]
CODES_LABEL = {"uniform": "uniform", "heterogeneous": "heterogeneous", "mixed": "mixed", "pure_pattern": "pure pattern"}
CODES_ABBR = {"uniform": "uni", "heterogeneous": "het", "mixed": "mix", "pure_pattern": "pat"}
MAPS_B = ["U1", "U3", "U2", "M1", "M2d"]
CAT_LABEL = {"only_true": "clean (preset)",
             "true_plus_false": "detected, with cluster peaks outside the point-spread region",
             "only_false": "cluster peaks outside the point-spread region only", "none": "no cluster"}
EXAMPLE = FL.FIGDIR / "inputs" / "fig2a_generator_example"
Q1 = FL.V / "sim" / "q1_v4" / "results"
SIM_CONFIG = FL.V / "sim" / "code" / "sim_config.json"
CRIT = {"preset": "preset", "eu10": "10 mm strongest-peak"}


def _wcag_white(rgb):
    c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return 1.05 / (lum + 0.05)


def open_edge(c):
    """(hex, contrast vs white, steps): the method hue darkened until it reaches OPEN_EDGE min_contrast on white."""
    h, l_, s_ = colorsys.rgb_to_hls(*to_rgb(c))
    k = 0
    while True:      # contrast of the 8-bit hex that is drawn
        hx = to_hex(colorsys.hls_to_rgb(h, l_ - k * OPEN_EDGE["l_step"], s_))
        if _wcag_white(to_rgb(hx)) >= OPEN_EDGE["min_contrast"] + OPEN_EDGE["margin"]:
            return hx, round(_wcag_white(to_rgb(hx)), 3), k
        k += 1


def tint(c, a):
    return FL.tint(c, a)


def panel_a(fig, F):
    """v3 Fig 2a, unchanged content (noise-free source current of one realisation, four codes)."""
    info = F.json(EXAMPLE.with_suffix(".json"))
    d = F.npz(EXAMPLE.with_suffix(".npz"))
    ex = info["example"]
    codes = [c for c in CODES_LABEL if f"current_{c}" in d.files]
    assert codes == list(info["codes"]), (codes, list(info["codes"]))
    cur = {c: d[f"current_{c}"] for c in codes}
    est = {c: d[f"mne_estimate_{c}"] for c in codes}
    n_src, n_c = cur[codes[0]].shape
    assert n_src == info["n_sources"] and n_c == info["n_conditions"]
    pooled = np.abs(np.concatenate([cur[c].ravel() for c in codes]))
    vmax = float(np.percentile(pooled, CLIP_PCT))
    emax = float(max(np.abs(est[c]).max() for c in codes))
    src_file = EXAMPLE.with_suffix(".json")
    VA = FL.PANELS / "Fig2" / "fig2a.values.json"
    for j, code in enumerate(codes):
        x = L["b_left"] + j * (L["b_w"] + L["b_gap"])
        ax = FL.axes_mm(fig, x, L["a_map_top"], L["b_w"], L["a_map_h"])
        im = ax.imshow(cur[code], cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax, interpolation="nearest", aspect="auto")
        ax.set_xticks([])
        if j == 0:
            ax.set_yticks([0, n_src - 1], labels=["centre", "edge"])
            ax.set_ylabel(f"sources ({F.nk('a', str(n_src), n_src, VA, 'n_sources', derivation='rows of the source-current matrix, ' + src_file.name)})", labelpad=1.0)
        else:
            ax.set_yticks([])
        FL.ftext(fig, x + L["b_w"] / 2, L["a_title_y"], CODES_LABEL[code], ha="center", va="top",
                 fontsize=FL.STYLE["fs_label"])
        st = L["a_map_top"] + L["a_map_h"] + L["a_strip_gap"]
        axs = FL.axes_mm(fig, x, st, L["b_w"], L["a_strip_h"])
        ims = axs.imshow(est[code][None, :], cmap=FL.CMAP_DIV, vmin=-emax, vmax=emax, interpolation="nearest",
                         aspect="auto")
        axs.set_xticks([])
        axs.set_yticks([])
        for a_ in (ax, axs):
            for sp in a_.spines.values():
                sp.set_linewidth(FL.STYLE["lw_thin"])
        if j == 0:
            FL.ftext(fig, x - L["a_lab_dx"], st + L["a_strip_h"] / 2, "MNE", ha="right", va="center",
                     fontsize=FL.STYLE["fs_tick"])
    y_x = L["a_map_top"] + L["a_map_h"] + L["a_strip_gap"] + L["a_strip_h"] + L["a_xlab_gap"]
    FL.ftext(fig, L["b_left"] + L["b_w"] + L["b_gap"] / 2, y_x,
             f"conditions ({F.nk('a', str(n_c), n_c, VA, 'n_conditions', derivation='columns of the source-current matrix, ' + src_file.name)}), in index order",
             ha="center", va="top", fontsize=FL.STYLE["fs_label"])
    t_cur, t_est = FL.floor_sig(vmax), FL.floor_sig(emax)
    for j, (mappable, label, t, ext) in enumerate(((im, "source current (nAm)", t_cur, "both"),
                                                     (ims, "MNE estimate (a.u.)", t_est, "neither"))):
        x = L["b_left"] + (2 + j) * (L["b_w"] + L["b_gap"]) + L["a_cb_inset"]
        cax = FL.axes_mm(fig, x, L["a_cb_top"], L["b_w"] - 2 * L["a_cb_inset"], L["a_cb_h"])
        FL.cbar(fig, cax, mappable, label, ticks=[-t, 0, t], orientation="horizontal", extend=ext)
    F.nk("a", FL.minus(f"{t_cur:g}"), vmax, VA, "vmax_current", derivation=f"{CLIP_PCT:g}th percentile of |current| "
         f"over the four maps, {src_file.name} (colour-bar limit; end tick = end_tick_current, truncated; as v3 Fig 2a)")
    F.nk("a", FL.minus(f"{t_est:g}"), emax, VA, "vmax_estimate", derivation=f"max |MNE estimate| over the four strips, "
         f"{src_file.name} (colour-bar limit; end tick = end_tick_estimate)")
    FL.save_values(VA, {"figure": "Fig2", "panel": "a", "source": FL.rel(src_file), "source_md5": FL.md5(src_file),
                        "n_sources": n_src, "n_conditions": n_c, "vmax_current": vmax, "end_tick_current": t_cur,
                        "vmax_estimate": emax, "end_tick_estimate": t_est, "clip_percentile": CLIP_PCT})
    F.panel("a", family="M", plotted="Generator output of one main-run realisation (v3 Fig 2a, unchanged): the "
            "noise-free source current (nAm) at every source of one patch (rows, centre to edge) for every condition "
            "(columns), one map per code; below each map the noise-free MNE estimate strip.",
            participant=info["participant"], modality=ex["modality"], patch=f"{ex['site']}-{ex['radius_mm']}",
            level=ex["level"], realisation_index=ex["realisation"], n_sources=n_src, n_conditions=n_c,
            colour_scale={"current_nAm": [-vmax, vmax], "clip_percentile": CLIP_PCT, "mne_au": [-emax, emax]},
            source=f"{FL.rel(EXAMPLE.with_suffix('.npz'))} and .json (v3 fig2a_example.py output)")


def panel_b(fig, F, d1, fw):
    x0, y0, w, h = BOX["b"]
    tab = d1["table"]["meg"]["E2"]
    grey = FL.STYLE["ink2"]
    # key (fill style = category), three rows inside the box, right of the letter zone
    hk = [Patch(fc=grey, lw=0), Patch(fc=grey, hatch="//////", ec="white", lw=0),
          Patch(fc=tint(grey, L["tint"]), lw=0), Patch(fc="white", ec=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])]
    order = [("only_true", 0), ("none", 3), ("true_plus_false", 1), ("only_false", 2)]
    rows = [[order[0], order[1]], [order[2]], [order[3]]]
    for r, items in enumerate(rows):
        for c, (cat, hi) in enumerate(items):
            fig.legend(handles=[hk[hi]], labels=[CAT_LABEL[cat]], loc="upper left", fontsize=FL.STYLE["fs_tick"],
                       handlelength=1.4, handleheight=0.8, handletextpad=0.4, borderaxespad=0, borderpad=0,
                       bbox_to_anchor=((x0 + 13.0 + c * 30.0) / W, 1 - (y0 + 0.3 + r * 2.7) / H))
    ax = FL.axes_mm(fig, x0 + 13.0, y0 + 11.5, 75.0, 31.0)
    counts = {}
    for g, m in enumerate(MAPS_B):
        counts[m] = {}
        col = FL.COLOURS[m]
        for j, code in enumerate(CODES):
            e = tab[m][code]
            n = e["n"]
            assert e["only_true"] + e["true_plus_false"] + e["only_false"] + e["none"] == n == 150
            for k in FL.CAT4:
                F.key("b", f"bar segment {k}", e[k], f"q1v4.D1.table.meg.E2.{m}.{code}.{k}")
            F.key("b", "of 150", n, f"q1v4.D1.table.meg.E2.{m}.{code}.n")
            counts[m][code] = {k: e[k] for k in FL.CAT4 + ["n", "true"]}
            i = g * 5 + j
            b0 = 0
            ax.bar(i, e["only_true"], bottom=b0, width=L["bar_w"], color=col, lw=0)
            b0 += e["only_true"]
            ax.bar(i, e["true_plus_false"], bottom=b0, width=L["bar_w"], color=col, hatch="//////", edgecolor="white", lw=0)
            b0 += e["true_plus_false"]
            ax.bar(i, e["only_false"], bottom=b0, width=L["bar_w"], color=tint(col, L["tint"]), lw=0)
            ax.bar(i, n, width=L["bar_w"], fill=False, edgecolor=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])
    ax.set_xlim(-0.7, 23.7)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 75, 150])
    ax.set_ylabel("realisations (preset), of 150", labelpad=1.5)
    xs = [g * 5 + j for g in range(len(MAPS_B)) for j in range(4)]
    ax.set_xticks(xs, labels=[CODES_ABBR[c] for _ in MAPS_B for c in CODES], rotation=90, fontsize=FL.STYLE["fs_tick"])
    ax.tick_params(axis="x", length=0, pad=1.0)
    FL.clean(ax)
    for g, m in enumerate(MAPS_B):
        ax.text(g * 5 + 1.5, -0.235, m, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=FL.STYLE["fs_label"], fontweight="bold", color=FL.STYLE["ink"])
    fwer = {}
    for mod, maps in (("meg", ["U1", "U3", "U2", "M1", "M2d"]), ("eeg", ["U1", "M1"])):
        for m in maps:
            e = fw[mod]["fwer_validation"][f"MNE|{m}|20"]
            fwer[f"{mod}|{m}"] = {"fwer": e["fwer"], "n_exceed": e["n_exceed"], "round": e["round"]}
            for f in ("fwer", "n_exceed", "round"):
                F.key("b", "legend (caption)", e[f], f"q1v4.fwer.{mod}.MNE.{m}.20.{f}")
            blk, nfiles = FL.block_text(fw[mod], e["round"])
            fwer[f"{mod}|{m}"]["block"] = blk
            F.key("b", "legend (caption)", blk, f"q1v4.fwer.{mod}.MNE.{m}.20.block")
    F.panel("b", family="C", plotted="Four-way outcome per realisation under the preset criterion, MEG, MNE, middle "
            "amplitude (E2): for each map and code, the 6 site x radius cells x 25 realisations = 150; stacked segments = "
            "clean (preset) / detected, with cluster peaks outside the point-spread region / cluster peaks outside the "
            "point-spread region only / no cluster; colour = map, fill style = category.",
            N="150 realisations per bar", criterion="preset", categories=CAT_LABEL, code_abbreviations=CODES_ABBR,
            maps=MAPS_B, counts=counts, legend_fwer_keys=fwer,
            fwer_key_form="q1v4.fwer.{meg,eeg}.MNE.<map>.20.{fwer,n_exceed,block,round} (S1 m5; legend only)")
    return counts


def panel_d(fig, F, d3, d5, design):
    x0, y0, w, h = BOX["d"]
    fx = [x0 + 10.0, x0 + 51.0]
    fw_, fy, fh = 34.0, y0 + 5.0, 34.0
    off = 0.2 / np.sqrt(2.0)
    sgn = {"meg": 1.0, "eeg": -1.0}
    base_s = 4.0                     # marker area (pt^2) per coincident cell
    maxcount = 0
    info = {}
    for f, crit in enumerate(("preset", "eu10")):
        ax = FL.axes_mm(fig, fx[f], fy, fw_, fh)
        ax.plot([0, 25], [0, 25], color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=1)
        info[crit] = {}
        for mod in ("meg", "eeg"):
            t = d3["table"][mod]
            idx = [i for i, e in enumerate(t) if e["level"] in ("E1", "E2", "E3")]
            assert idx == list(range(72)), idx[:5]
            pts = {}
            for i in idx:
                e = t[i]
                assert e["n"] == 25
                u, m = e[crit]["U1"], e[crit]["M1"]
                F.key("d", "point x", u, f"q1v4.D3.table.{mod}.{i}.{crit}.U1")
                F.key("d", "point y", m, f"q1v4.D3.table.{mod}.{i}.{crit}.M1")
                pts[(u, m)] = pts.get((u, m), 0) + 1
            su = sum(t[i][crit]["U1"] for i in idx)
            sm = sum(t[i][crit]["M1"] for i in idx)
            kk = f"q1v4.D5.primary.{mod}~{crit}~M1_vs_U1"
            dd = d5["primary"][f"{mod}|{crit}|M1_vs_U1"]
            assert su == dd["table_2x2"]["U1_true"] and sm == dd["table_2x2"]["M1_true"], (mod, crit)
            xy = np.array(list(pts.keys()), float)
            cnt = np.array(list(pts.values()), float)
            maxcount = max(maxcount, int(cnt.max()))
            col = FL.MOD[mod.upper()]
            ax.scatter(xy[:, 0] - sgn[mod] * off, xy[:, 1] + sgn[mod] * off, s=base_s * cnt,
                       marker=FL.MOD_MARKER[mod.upper()], facecolor=FL.tint(col, 0.55), edgecolor=col,
                       linewidth=0.5, zorder=3 if mod == "meg" else 2, clip_on=False)
            info[crit][mod] = {"n_cells": len(idx), "n_positions": int(len(pts)), "max_coincident": int(cnt.max()),
                               "sum_U1_true": su, "sum_M1_true": sm}
            for fld in ("M1_true", "U1_true"):
                F.key("d", "legend (caption)", dd["table_2x2"][fld], f"{kk}.table_2x2.{fld}")
            for fld in ("B_M1_only", "C_other_only", "conditional_odds_ratio_B_over_C", "p_holm"):
                F.key("d", "legend (caption)", dd[fld], f"{kk}.{fld}")
            F.key("d", "legend (caption)", dd["odds_ratio_ci95_exact"][0], f"{kk}.odds_ratio_ci95_exact.lo")
            F.key("d", "legend (caption)", dd["odds_ratio_ci95_exact"][1], f"{kk}.odds_ratio_ci95_exact.hi")
        ax.set_xlim(-0.8, 25.8)
        ax.set_ylim(-0.8, 25.8)
        ax.set_aspect("equal")
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_yticks([0, 5, 10, 15, 20, 25])
        FL.clean(ax)
        ax.set_xlabel("U1 detections, of 25", labelpad=1)
        if f == 0:
            ax.set_ylabel("M1 detections, of 25", labelpad=1)
        FL.ftext(fig, fx[f] + fw_ / 2, y0 + 0.5, CRIT[crit], ha="center", va="top", fontsize=FL.STYLE["fs_label"])
    # keys: modality and size (area = number of cells at one position)
    ky = fy + fh + 8.4
    hm = [Line2D([], [], ls="", marker=FL.MOD_MARKER[m], ms=np.sqrt(base_s * 4), mfc=FL.tint(FL.MOD[m], 0.55),
                 mec=FL.MOD[m], mew=0.5) for m in ("MEG", "EEG")]
    fig.legend(handles=hm, labels=["MEG", "EEG"], loc="upper left", ncol=2, fontsize=FL.STYLE["fs_tick"],
               handletextpad=0.3, columnspacing=1.0, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(fx[0] / W, 1 - ky / H))
    steps = [1, 5, 15]
    hs = [Line2D([], [], ls="", marker="o", ms=np.sqrt(base_s * k), mfc="white", mec=FL.STYLE["ink2"], mew=0.5)
          for k in steps]
    fig.legend(handles=hs, labels=[f"{k}" for k in steps], loc="upper left", ncol=3, fontsize=FL.STYLE["fs_tick"],
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0, borderpad=0, title="cells at one point",
               title_fontsize=FL.STYLE["fs_tick"], alignment="left", bbox_to_anchor=(fx[1] / W, 1 - (ky - 0.3) / H))
    for mod in ("meg", "eeg"):
        F.key("d", "legend (caption)", design[mod], f"q1v4.design.n_heads.{mod}")
    F.panel("d", family="Sc", plotted="Per simulated cell (72 per modality: 6 site x radius x 4 codes x 3 amplitudes E1-E3; "
            "the S2 cells are excluded), the number of realisations of 25 with a true detection for U1 (x) and M1 (y). "
            "Facets: preset; 10 mm strongest-peak. Identity line in grey. Each modality is read on its own: MEG and EEG "
            "come from different Q1 head sets (legend tokens q1v4.design.n_heads.meg / .eeg).",
            criterion=CRIT, N="25 realisations per cell; 72 cells per modality", encoding={
                "MEG": f"{FL.MOD['MEG']} circle", "EEG": f"{FL.MOD['EEG']} triangle",
                "coincident points": f"one marker per position, area proportional to the number of cells ({base_s} pt^2 "
                                     "per cell); key 1 / 5 / 15", "modality offset": "MEG +0.2, EEG -0.2 detection "
                                     "units along the normal of the identity line (deterministic; FIG_RULINGS_S0 K14)"},
            per_facet=info, max_coincident=maxcount, n_heads={"meg": design["meg"], "eeg": design["eeg"]},
            checks="per-facet sums over the 72 cells equal q1v4.D5 table_2x2 U1_true / M1_true")


def panel_e(fig, F, sc):
    """v3 Fig 2c content (paired peak-error differences vs U1); names updated (WN §9-§11)."""
    x0, y0, w, h = BOX["e"]
    rtag = f"{sc['methods']['searchlight_radius_mm']:g}"
    dn = F.json(FL.SIMQC / "G2_DIGEST_NUMBERS.json")
    ple = F.json(FL.SIM / "fig2c_ple_meg.json")
    hq = F.json(FL.SIM / "H_Q1_verdict.json")
    codes = [c for c in dn["meg_E2_by_code_method"].keys() if c != "all"]
    patches = list(dn["meg_E2_by_patch"].keys())
    hq_code = hq["condition"]["code"]
    ax = FL.axes_mm(fig, x0 + 12.0, y0 + 8.0, 74.0, 35.0)
    meths = ["M1", "M2", "M2d", "M2e"]
    hq_method = [k[len("p_a_"):-len("_less")] for k in hq if k.startswith("p_a_") and k != "p_a_U1_less"][0]
    assert hq_method == "M2"
    ifg15 = f"IFG_{max(sc['patch_radii_mm']):g}"
    assert ifg15 in patches
    G2 = "results_remote/sim_qc/G2_DIGEST_NUMBERS.json"
    pairs_info, edges = {}, {}
    for i, m in enumerate(meths):
        diffs, is_hq, is_ifg = [], [], []
        for code in codes:
            for p in patches:
                a = ple["entries"][f"meg_{code}_{p}_E2|MNE|{m}|{rtag}"]
                b = ple["entries"][f"meg_{code}_{p}_E2|MNE|U1|{rtag}"]
                for r in range(len(a["r"])):
                    ok = (a["detected"][r] and b["detected"][r] and not a["contralateral_censored"][r]
                          and not b["contralateral_censored"][r] and a["ple_geo"][r] is not None
                          and b["ple_geo"][r] is not None)
                    if ok:
                        diffs.append(a["ple_geo"][r] - b["ple_geo"][r])
                        is_hq.append(code == hq_code and m == hq_method)
                        is_ifg.append(p == ifg15)
        d = np.array(diffs)
        is_hq, is_ifg = np.array(is_hq), np.array(is_ifg)
        dnp = dn["meg_E2_paired"]["all"][f"{m}-U1"]
        assert len(d) == dnp["n_both_ipsi"], (m, len(d), dnp["n_both_ipsi"])
        assert abs(np.median(d) - dnp["ple_geo_diff_median_ipsi"]) < 1e-3, m
        n_hq_ipsi = int(is_hq.sum())
        if m == hq_method:
            assert n_hq_ipsi == hq["n_ipsilateral_pairs"], (n_hq_ipsi, hq["n_ipsilateral_pairs"])
            F.key("e", "ringed points (count)", n_hq_ipsi, FL.num_key("results_remote/sim/H_Q1_verdict.json",
                                                                       ["n_ipsilateral_pairs"]))
        pairs_info[m] = {"n_pairs": int(len(d)), "median_mm": float(np.median(d)), "n_prespecified_ringed": n_hq_ipsi,
                         "n_IFG15_pairs": int(is_ifg.sum())}
        bins = np.round(d / L["swarm_bin_mm"]).astype(int)
        xoff = np.zeros(len(d))
        for bval in np.unique(bins):
            idx = np.flatnonzero(bins == bval)
            idx = idx[np.lexsort((~is_hq[idx], ~is_ifg[idx]))]
            k = len(idx)
            dx = min(L["swarm_dx"], 2 * L["col_half"] / max(k, 1))
            xoff[idx] = (np.arange(k) - (k - 1) / 2) * dx
        col = FL.COLOURS[m]
        ecol, ecr, ek = open_edge(col)
        edges[m] = {"palette": col, "open_edge": ecol, "contrast_vs_white": ecr, "darkening_steps": ek,
                    "palette_contrast_vs_white": round(_wcag_white(to_rgb(col)), 3)}
        # F3: site by fill -- IFG-15 filled in the method colour, other patches open (white) with a darker
        # method-hue edge (>= 3:1 on white, 0.8 pt); pre-specified pairs keep the black ring
        for sel, fc, ec, lw, z in ((~is_ifg & ~is_hq, "white", ecol, L["open_lw"], 2),
                                   (is_ifg & ~is_hq, col, col, L["ms_edge"], 3),
                                   (~is_ifg & is_hq, "white", FL.STYLE["ink"], L["ring_lw"], 4),
                                   (is_ifg & is_hq, col, FL.STYLE["ink"], L["ring_lw"], 5)):
            ax.scatter(i + xoff[sel], d[sel], s=L["ms"] ** 2, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        med = dnp["ple_geo_diff_median_ipsi"]
        lo, hi = dnp["ple_geo_diff_ci"]
        ax.plot([i - L["col_half"], i + L["col_half"]], [med, med], color=FL.STYLE["ink"], lw=FL.STYLE["lw_max"], zorder=6)
        # F4: the 95% CI as a vertical bar centred on the column, crossing the median line
        ax.plot([i, i], [lo, hi], color=FL.STYLE["ink"], lw=FL.STYLE["lw_max"], zorder=6, solid_capstyle="butt",
                clip_on=False)
        base = ["meg_E2_paired", "all", f"{m}-U1"]
        F.key("e", f"n = {dnp['n_both_ipsi']}", dnp["n_both_ipsi"], FL.num_key(G2, base + ["n_both_ipsi"]))
        F.key("e", "median line", med, FL.num_key(G2, base + ["ple_geo_diff_median_ipsi"]))
        F.key("e", "CI bar low", lo, FL.num_key(G2, base + ["ple_geo_diff_ci", 0]))
        F.key("e", "CI bar high", hi, FL.num_key(G2, base + ["ple_geo_diff_ci", 1]))
    ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=1)
    ax.set_xticks(range(len(meths)))
    ax.set_xticklabels([f"{m}−U1\nn = {dn['meg_E2_paired']['all'][m + '-U1']['n_both_ipsi']}" for m in meths])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(meths) - 0.4)
    ax.set_ylabel("peak error, method − U1 (mm)", labelpad=1)
    FL.clean(ax)
    gk = FL.STYLE["ink2"]
    ring_lab = f"pairs in the pre-specified test ({hq_method}−U1, {CODES_LABEL.get(hq_code, hq_code)} code)"   # F2
    hdl = [Line2D([], [], ls="", marker="o", ms=L["ms"], mfc="white", mec=gk, mew=L["open_lw"]),
           Line2D([], [], ls="", marker="o", ms=L["ms"], mfc=gk, mec=gk, mew=L["ms_edge"]),
           Line2D([], [], ls="", marker="o", ms=L["ms"], mfc="white", mec=FL.STYLE["ink"], mew=L["ring_lw"]),
           Line2D([], [], color=FL.STYLE["ink"], lw=FL.STYLE["lw_max"], marker="|", ms=FL.STYLE["fs_tick"] * 1.2,
                  mec=FL.STYLE["ink"], mew=FL.STYLE["lw_max"])]      # F4 glyph: median line crossed by the CI bar
    labs = ["other patches", ifg15.replace("_", "-"), ring_lab, "median, 95% CI"]
    fig.legend(handles=hdl, labels=labs, loc="upper left", ncol=2, fontsize=FL.STYLE["fs_tick"], handletextpad=0.5,
               borderaxespad=0, borderpad=0, labelspacing=0.25, columnspacing=1.2,
               bbox_to_anchor=((x0 + 12.0) / W, 1 - (y0 + 0.4) / H))
    F.panel("e", family="D", plotted="Per-realisation paired difference in geodesic peak localisation error (method minus "
            "U1) for M1, M2, M2d and M2e; one dot per realisation in which both maps detected with an ipsilateral peak "
            "(v3 Fig 2c content, now Fig 2e).", conditions=f"MEG, MNE, middle amplitude (E2), all {len(codes)} codes and "
            f"{len(patches)} patches, {rtag}-mm searchlight", names={m: FL.NAMES[m] for m in ["U1"] + meths},
            encodings={"filled dots (method colour)": f"{ifg15.replace('_', '-')} realisations",
                       f"open dots (white, darker method-hue edge, {L['open_lw']} pt)": "realisations at the other "
                       "patches",
                       "black ring": ring_lab, "black horizontal line": "median",
                       "black vertical bar, centred, crossing the median": "95% CI (G2_DIGEST, bootstrap over pairs)"},
            open_dot_edges=edges, open_edge_rule=dict(OPEN_EDGE, lw_pt=L["open_lw"], space="HLS lightness",
                                                      contrast="WCAG 2.1 relative luminance vs white"),
            computed_check=pairs_info)


def main():
    F = FL.Fig4(STEM, __file__, {"a": "M", "b": "C", "c": "A", "d": "Sc", "e": "D"})
    sc = F.json(SIM_CONFIG)
    d1 = F.json(Q1 / "D1_fourway.json")
    d3 = F.json(Q1 / "D3_crossover_cells.json")
    d5 = F.json(Q1 / "D5_paired_tests.json")
    fw = {m: F.json(FL.SIM / f"thresholds_{m}.json") for m in ("meg", "eeg")}
    design = FL.q1_heads(F)
    fig = FL.figure(W, H)
    panel_a(fig, F)
    panel_b(fig, F, d1, fw)
    panel_d(fig, F, d3, d5, design)
    panel_e(fig, F, sc)
    res = FL.place_map(fig, F, PKG_C, *BOX["c"][:2], panel_letter="c")
    F.panel("c", family="A", executor="EXEC-FIG", package=f"$F/maps/{PKG_C}", composed=res is not None,
            companion="Supplementary Fig S8 (EEG) is the Fig 2c companion")
    F.facts["letter_map_v4_stage1"] = {"a": "a", "b": "b", "e": "c", "c": "d", "d": "e"}
    F.facts["letter_map_rule"] = "old stage-1 letter -> reading-order letter (lead ruling on CHK-FIG part B F5)"
    for k, b in BOX.items():
        FL.letter4(fig, b[0], b[1], k)
    F.facts["boxes_mm"] = BOX
    F.facts["band_shift_mm"] = {"rows": ["b", "c", "d", "e"], "up_mm": BAND_SHIFT, "rule": "lead D5: internal white "
                                "band between a and b <= 5 mm (was 7.9 mm)"}
    F.facts["letter_zone_violations"] = FL.zone_check(fig, BOX)
    F.save(fig)


if __name__ == "__main__":
    main()
