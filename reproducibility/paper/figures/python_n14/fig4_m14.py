# fig4_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/fig4.py (md5 db6dcdeabba61880212f0582cc32833c); substitutions in figures/v4/code_m14/COPIES.json.
"""fig4.py -- EXEC-FIGD v4 Fig 4 (180 x 145 mm). FIG_SPEC_V4 r1 §3 Fig 4 + S1 alignment (m6, m10, MJ2).
Panel a is derived from v3 figures/code/fig4.py (md5 2ddb9f75565e98216d70b4c655ac7a78) panel_a, minus the A2 column
(A2 moves to FigS11); the v3 file is not edited.
  a L  group-mean partial rho time courses, A1 (H1 span) and B1 (H2 span); rows gradiometers, HG ROI, STG ROI;
       colour + line style = distance (crossnobis solid green, correlation dashed blue); cluster bars above the
       traces in the method style (crossnobis filled, correlation open; CHK-FIG B F1)        box (0, 4) 112 x 82
  c A  EXEC-FIG package Fig4c via draw_spec, enlarged up to 1.3x within the 600-dpi floor and the page (F12)
                                                                                             box (112, 4) 60s x 50s
  b M  per-listener A1 and B1 partial rho, gradiometers, crossnobis, 31 windows; H1-mean column;
       rows sorted by H1 mean; one symmetric diverging scale, limit = max |rho| rounded up to 2 decimals (F14)
                                                                                             box (0, 90) 180 x 50
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "Fig4"
W, H = 180.0, 145.0
BOX = {"a": (0.0, 4.0, 112.0, 82.0), "c": (112.0, 4.0, 60.0, 50.0), "b": (0.0, 90.0, 180.0, 50.0)}
C_SCALE = 1.3   # requested enlargement of 4c (lead ruling F12); place_map caps it (600-dpi floor, page)
LA = {"left": 14.0, "w": 44.0, "gap": 7.0, "top": 16.0, "h": 17.7, "vgap": 5.2, "leg_top": 4.4, "row_x": 2.0,
      "sem_alpha": 0.22, "bar_h": 0.9, "bar_pitch": 1.45, "bar_pad": 0.3, "open_lw": 0.6, "dash": (3.0, 1.6)}
LB = {"id_right": 10.6, "dia_x": 2.6, "left": 11.6, "cw": 2.2, "rh": 3.0, "top": 96.5, "hcol_gap": 1.4, "hcol_w": 3.0,
      "b1_left": 90.0, "cb_x": 160.5, "cb_w": 1.4, "cb_h": 24.0, "out_lw": 0.8}
DIST = {"crossnobis": "M2", "correlation": "M1"}
DIST_LS = {"crossnobis": "-", "correlation": (0, LA["dash"])}        # F1: correlation dashed (trace and legend)
DIST_OPEN = {"crossnobis": False, "correlation": True}               # F1: crossnobis filled bars, correlation open
DIST_NAME = {"crossnobis": FL.NAMES["RSAxn"], "correlation": FL.NAMES["RSAcorr"]}
ROW_LABEL = {"grad": "gradiometers", "HG": "HG ROI", "STG": "STG ROI"}
GS_P = FL.GROUP / "group_sensor.json"
GSRC_P = FL.GROUP / "group_source.json"
PP_P = FL.GROUP / "group_sensor_per_participant.npz"
P4 = FL.PANELS / "Fig4"


def dia(fig, x, y):
    """Small ink diamond marker at (x, y) mm (dual-system listener mark)."""
    fig.add_artist(Line2D([x / W], [1 - y / H], ls="", marker="D", ms=2.2, mfc=FL.STYLE["ink"], mec=FL.STYLE["ink"],
                          mew=0.5, transform=fig.transFigure))


def tc_get(gs, gsrc, row, dist, model):
    if row == "grad":
        fld = f"olc/grad/prho_{dist}_{model}"
        return gs["time_courses_meg"][fld], FL.GS_REL, ["time_courses_meg", fld]
    fld = f"olc/{row}/prho_{dist}_{model}"
    return gsrc["meg_time_courses"][fld], FL.GSRC_REL, ["meg_time_courses", fld]


def spans(F, gs):
    """H1 (A1) and H2 (B1) spans from GS windows and GS H1_windows / H2_windows (keyed edges)."""
    w = gs["windows"]
    out = {}
    for H_, model in (("H1", "A1"), ("H2", "B1")):
        idx = gs[f"{H_}_windows"]
        hyp = gs["hypotheses"][f"{H_}/olc/crossnobis"]
        assert hyp["model"] == model
        assert [list(w[i]) for i in idx] == [list(x) for x in hyp["windows_ms"]]
        assert idx == list(range(idx[0], idx[-1] + 1))
        a0, a1 = w[idx[0]][0], w[idx[-1]][1]
        out[model] = (H_, a0, a1, idx)
    return out


def panel_a(fig, F, gs, gsrc, sp, alpha_cl):
    w = gs["windows"]
    xc = FL.win_centres(w)
    models = ["A1", "B1"]
    rows = ["grad", "HG", "STG"]
    n_row = {"grad": gs["n_meg"], "HG": gsrc["n_meg"], "STG": gsrc["n_meg"]}
    n_key = {"grad": FL.num_key(FL.GS_REL, ["n_meg"]), "HG": FL.num_key(FL.GSRC_REL, ["n_meg"]),
             "STG": FL.num_key(FL.GSRC_REL, ["n_meg"])}
    drawn, grid = {}, {}
    for ri, row in enumerate(rows):
        for ci, model in enumerate(models):
            ax = FL.axes_mm(fig, LA["left"] + ci * (LA["w"] + LA["gap"]), LA["top"] + ri * (LA["h"] + LA["vgap"]),
                            LA["w"], LA["h"])
            grid.setdefault(row, []).append(ax)
            ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
            ax.axvline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
            hname, s0, s1, idx = sp[model]
            ax.axvspan(s0, s1, color=FL.STYLE["span"], lw=0, zorder=0)
            if ri == 0:
                ax.text(s0, 1, hname, transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                        fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
                F.key("a", f"{hname} span start", s0, FL.num_key(FL.GS_REL, ["windows", idx[0], 0]))
                F.key("a", f"{hname} span end", s1, FL.num_key(FL.GS_REL, ["windows", idx[-1], 1]))
            for dist in DIST:
                d, rel, base = tc_get(gs, gsrc, row, dist, model)
                m, se = np.asarray(d["mean"], float), np.asarray(d["sem"], float)
                assert len(m) == len(se) == len(w) == 31
                assert d["n"] == n_row[row], (row, d["n"], n_row[row])
                c = FL.COLOURS[DIST[dist]]
                ax.fill_between(xc, m - se, m + se, color=c, alpha=LA["sem_alpha"], lw=0)
                ax.plot(xc, m, color=c, lw=FL.STYLE["lw_data"], ls=DIST_LS[dist])
                for i in range(len(m)):
                    F.key("a", "trace mean", float(m[i]), FL.num_key(rel, base + ["mean", i]))
                    F.key("a", "trace s.e.m.", float(se[i]), FL.num_key(rel, base + ["sem", i]))
                drawn[f"{row}|{model}|{dist}"] = {"rel": rel, "base": base, "n": d["n"], "n_signs": d["n_signs"],
                                                  "threshold_t": d["threshold_t"], "clusters": d["clusters"]}
            ax.set_xlim(w[0][0], w[-1][1])
            if ri == 0:
                ax.set_title(model, fontsize=FL.STYLE["fs_label"], fontweight="bold", pad=FL.STYLE["fs_tick"])
            if ci == 0:
                ax.set_ylabel("partial ρ", labelpad=1.5)
            if ri == len(rows) - 1:
                ax.set_xlabel("time (ms)")
            else:
                ax.tick_params(labelbottom=False)
            FL.clean(ax)
        yc = LA["top"] + ri * (LA["h"] + LA["vgap"]) + LA["h"] / 2
        ntxt = F.key("a", f"N = {n_row[row]}", n_row[row], n_key[row])
        FL.ftext(fig, LA["row_x"], yc, f"{ROW_LABEL[row]}, {ntxt}", rotation=90, ha="center", va="center",
                 fontsize=FL.STYLE["fs_label"])
    out = {}
    zone = LA["bar_pad"] + len(DIST) * LA["bar_pitch"]          # mm above the data range that holds the bar rows
    for row, axs in grid.items():
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
        hi2 = hi + (hi - lo) * zone / (LA["h"] - zone)
        sy = (hi2 - lo) / LA["h"]                                 # data units per mm
        for ci, a in enumerate(axs):
            a.set_ylim(lo, hi2)
            a.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if ci:
                a.tick_params(labelleft=False)
            model = models[ci]
            for k, dist in enumerate(DIST):
                info = drawn[f"{row}|{model}|{dist}"]
                y = hi2 - sy * (LA["bar_pad"] + LA["bar_h"] / 2 + k * LA["bar_pitch"])
                dr = FL.cluster_bars(a, info["clusters"], w, y, FL.COLOURS[DIST[dist]], alpha_cl, h_mm=LA["bar_h"],
                                     open_bar=DIST_OPEN[dist], open_lw=LA["open_lw"])
                for c in dr:
                    for f in ("start_ms", "end_ms", "p_fwer"):
                        F.key("a", f"cluster bar {f}", c[f],
                              FL.num_key(info["rel"], info["base"] + ["clusters", c["index"], f]))
                out[f"{row}|{model}|{dist}"] = {"source": f"{info['rel']}:{'/'.join(info['base'])}", "n": info["n"],
                                                "n_signs": info["n_signs"], "cluster_forming_t": info["threshold_t"],
                                                "clusters_drawn": dr, "all_clusters": info["clusters"]}
    return out


def panel_b(fig, F, gs, pp):
    x0, y0, bw, bh = BOX["b"]
    subs = [str(s) for s in pp["olc__grad__prho_crossnobis_A1__subjects"]]
    assert subs == [str(s) for s in pp["olc__grad__prho_crossnobis_B1__subjects"]]
    hyp1, hyp2 = gs["hypotheses"]["H1/olc/crossnobis"], gs["hypotheses"]["H2/olc/crossnobis"]
    assert hyp1["subjects"] == subs == hyp2["subjects"] and len(subs) == gs["n_meg"]
    A = np.asarray(pp["olc__grad__prho_crossnobis_A1"], float)
    B = np.asarray(pp["olc__grad__prho_crossnobis_B1"], float)
    assert A.shape == B.shape == (len(subs), 31)
    i1, i2 = gs["H1_windows"], gs["H2_windows"]
    h1 = np.asarray(hyp1["per_subject"], float)
    # stage-1 assert (FIG_SPEC 4b): npz window means equal the keyed per_subject values, listener by listener
    assert np.max(np.abs(A[:, i1].mean(1) - h1)) < 1e-12
    assert np.max(np.abs(B[:, i2].mean(1) - np.asarray(hyp2["per_subject"], float))) < 1e-12
    order = np.argsort(-h1, kind="stable")
    assert len(set(h1.tolist())) == len(h1), "tied H1 means"
    dual = sorted(set(gs["meg_subjects"]) & set(gs["eeg_subjects"]), key=subs.index)
    vmax = float(max(np.abs(A).max(), np.abs(B).max(), np.abs(h1).max()))
    clim = float(np.ceil(round(vmax * 100, 9)) / 100)           # F14: max |rho| rounded up to 2 decimals; nothing clips
    assert clim >= vmax
    norm = Normalize(-clim, clim)
    cmap = FL.CMAP_DIV
    w = gs["windows"]
    xc = FL.win_centres(w)
    step = float(xc[1] - xc[0])
    assert np.allclose(np.diff(xc), step)
    ny = len(subs)
    hgt = ny * LB["rh"]
    fw = len(xc) * LB["cw"]
    facets = [("A1", A, LB["left"], "H1", i1), ("B1", B, LB["b1_left"], "H2", i2)]
    tick_ms = [0, 200, 400]
    for name, M, xl, hn, idx in facets:
        ax = FL.axes_mm(fig, xl, LB["top"], fw, hgt)
        ax.imshow(M[order], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
                  extent=(-0.5, len(xc) - 0.5, ny - 0.5, -0.5))
        ax.add_patch(Rectangle((idx[0] - 0.5, -0.5), len(idx), ny, fill=False, ec=FL.STYLE["ink"], lw=LB["out_lw"],
                               clip_on=False, zorder=4))
        ax.text(idx[0] - 0.5, -0.6, hn, ha="left", va="bottom", fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink"])
        tpos = [int(np.flatnonzero(np.isclose(xc, t))[0]) for t in tick_ms]
        ax.set_xticks(tpos, labels=[FL.minus(f"{t:g}") for t in tick_ms])
        ax.set_yticks([])
        ax.set_xlabel("time (ms)", labelpad=1.0)
        for s in ax.spines.values():
            s.set_linewidth(FL.STYLE["lw_thin"])
        ax.tick_params(axis="x", width=FL.STYLE["lw_thin"], length=FL.STYLE["tick_len"], pad=1.0)
        FL.ftext(fig, xl + fw / 2, LB["top"] - 3.2, name, ha="center", va="bottom", fontsize=FL.STYLE["fs_label"],
                 fontweight="bold")
    # H1-mean column at the right of the A1 facet, same diverging scale
    hx = LB["left"] + fw + LB["hcol_gap"]
    axh = FL.axes_mm(fig, hx, LB["top"], LB["hcol_w"], hgt)
    axh.imshow(h1[order][:, None], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
               extent=(-0.5, 0.5, ny - 0.5, -0.5))
    axh.set_xticks([])
    axh.set_yticks([])
    for s in axh.spines.values():
        s.set_linewidth(FL.STYLE["lw_thin"])
    FL.ftext(fig, hx + LB["hcol_w"] / 2, LB["top"] - 0.4, "H1 mean", ha="center", va="bottom",
             fontsize=FL.STYLE["fs_tick"])
    for r, si in enumerate(order):
        s = subs[si]
        F.key("b", "H1 mean cell", float(h1[si]),
              FL.num_key(FL.GS_REL, ["hypotheses", "H1/olc/crossnobis", "per_subject", int(si)]))
        yy = LB["top"] + r * LB["rh"] + LB["rh"] / 2
        FL.ftext(fig, LB["id_right"], yy, s, ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
        if s in dual:
            dia(fig, LB["dia_x"], yy)
    # colour bar (limits from the data: NEEDS_KEY, FIG_SPEC S1 m6)
    vfile = P4 / "fig4b.values.json"
    cax = FL.axes_mm(fig, LB["cb_x"], LB["top"], LB["cb_w"], LB["cb_h"])
    t = clim
    FL.cbar(fig, cax, FL.scalar_mappable(cmap, -clim, clim), "partial ρ", ticks=[-t, 0, t])
    F.nk("b", "data max |rho| (caption)", vmax, vfile, "vmax", derivation="max |value| over the A1 and B1 matrices "
         f"(2 x {len(subs)} x 31) and the H1-mean column")
    F.nk("b", FL.minus(f"{-t:g}") + " / " + f"{t:g}", t, vfile, "clim", derivation="symmetric colour limit = vmax "
         "rounded up to 2 decimals (lead ruling F14); colour-bar end ticks")
    ky = LB["top"] + LB["cb_h"] + 7.0
    dia(fig, LB["cb_x"] + 0.7, ky + 1.1)
    FL.ftext(fig, LB["cb_x"] + 2.2, ky, "MEG and EEG\nsensor data", ha="left", va="top", fontsize=FL.STYLE["fs_tick"],
             linespacing=1.1)
    vals = {"panel": "Fig4b", "source": FL.rel(PP_P), "source_md5": F.inputs[str(PP_P.resolve())],
            "fields": ["olc__grad__prho_crossnobis_A1", "olc__grad__prho_crossnobis_B1"], "subjects": subs,
            "row_order": [subs[i] for i in order], "row_rule": "H1 mean, descending",
            "dual_system": dual, "dual_rule": "GS meg_subjects intersect eeg_subjects",
            "A1": A.tolist(), "B1": B.tolist(), "H1_mean": h1.tolist(), "vmax": vmax, "clim": clim,
            "clim_rule": "vmax rounded up to 2 decimals (ceil); colour bar from -clim to clim, end ticks at +-clim",
            "outlines": {"A1": {"H1_windows": i1}, "B1": {"H2_windows": i2}}, "tick_ms": tick_ms,
            "check": "npz mean over H1_windows (A1) and H2_windows (B1) equals GS hypotheses per_subject (max |diff| < 1e-12)"}
    FL.save_values(vfile, vals)
    F.key("b", "listeners with H1 mean > 0 (caption)", int((h1 > 0).sum()), f"num:{FL.QD_REL}:values/h1_npos/value")
    F.key("b", f"N = {gs['n_meg']} (caption)", gs["n_meg"], FL.num_key(FL.GS_REL, ["n_meg"]))
    return {"row_order": vals["row_order"], "dual_system": dual, "vmax": vmax, "colour_limits": [-clim, clim],
            "values_file": FL.rel(vfile)}


def main():
    F = FL.Fig4(STEM, __file__, {"a": "L", "b": "M", "c": "A"})
    gs = F.json(GS_P)
    gsrc = F.json(GSRC_P)
    pp = F.npz(PP_P)
    fig = FL.figure(W, H)
    alpha_cl = FL.cluster_alpha(F, "a")
    F.key("a", "cluster FWER level (caption)", alpha_cl, "cfg:stats/alpha/value",
          note="manuscript cfg token; figures/inputs/config_A.json")
    sp = spans(F, gs)
    a_out = panel_a(fig, F, gs, gsrc, sp, alpha_cl)
    handles = [Line2D([], [], color=FL.COLOURS[DIST[d]], lw=FL.STYLE["lw_data"], ls=DIST_LS[d]) for d in DIST]
    labels = [DIST_NAME[d] for d in DIST]
    signs_drawn = {d["sign"] for v in a_out.values() for d in v["clusters_drawn"]}
    neg_drawn = [dict(trace=k, **{f: d[f] for f in ("start_ms", "end_ms", "p_fwer")}) for k, v in a_out.items()
                 for d in v["clusters_drawn"] if d["sign"] == "negative"]  # m14: drawn by the same two-sided rule
    for d in DIST:      # F1: one cluster entry per method, in the method's bar style
        c = FL.COLOURS[DIST[d]]
        handles.append(Patch(fc="white" if DIST_OPEN[d] else c, ec=c,
                             lw=LA["open_lw"] if DIST_OPEN[d] else FL.STYLE["lw_thin"]))
        labels.append(f"cluster, {d} distance")
    fig.legend(handles=handles, labels=labels, loc="upper left", ncol=2, frameon=False, fontsize=FL.STYLE["fs_tick"],
               handleheight=0.55, handlelength=2.6, columnspacing=2.0, labelspacing=0.35, borderaxespad=0,
               borderpad=0, bbox_to_anchor=(LA["left"] / W, 1 - LA["leg_top"] / H))
    F.panel("a", family="L", plotted="Group-mean partial Spearman rho (model RDM vs neural RDM, frozen covariates "
            "partialled out, overlap-corrected) per 50-ms window (31 windows, plotted at window centres) +- 1 s.e.m. "
            "across listeners, for A1 (H1 span shaded) and B1 (H2 span shaded); rows: gradiometers (sensor RDM, "
            f"N = {gs['n_meg']}), HG and STG ROI source RDMs (MEG, N = 9). Crossnobis distance: solid green trace and filled green "
            "cluster bars; correlation distance: dashed blue trace and open blue cluster bars. Bars above the traces: "
            "two-sided sign-flip cluster-mass clusters with FWER p < 0.05" + (" (all drawn clusters are positive)." if not neg_drawn
            else "; negative clusters are drawn in the bar style of their method (listed in negative_clusters_drawn)."),
            names={"crossnobis": DIST_NAME["crossnobis"], "correlation": DIST_NAME["correlation"]},
            colours={"crossnobis": FL.COLOURS["M2"], "correlation": FL.COLOURS["M1"]},
            line_styles={"crossnobis": "solid", "correlation": f"dashed {LA['dash']} (on, off in units of line width)"},
            cluster_bar_styles={"crossnobis": "filled", "correlation": f"open, {LA['open_lw']} pt edge"},
            cluster_bar_mm={"height": LA["bar_h"], "pitch": LA["bar_pitch"]},
            spans={m: {"name": v[0], "ms": [v[1], v[2]], "windows": v[3]} for m, v in sp.items()},
            cluster_alpha=alpha_cl, cluster_signs_drawn=sorted(signs_drawn), negative_clusters_drawn=neg_drawn, per_trace=a_out,
            v3_change="v3 Fig 4a minus the A2 column (A2 in FigS11)")
    res = FL.place_map(fig, F, "Fig4c", *BOX["c"][:2], scale=C_SCALE)
    F.panel("c", family="A", executor="EXEC-FIG", package="$F/maps/Fig4c", composed=res is not None,
            scale=res["scale_record"] if res else None)
    if res is not None:
        b = res["bbox_mm"]
        BOX["c"] = (b[0], b[1], b[2] - b[0], b[3] - b[1])
    b_out = panel_b(fig, F, gs, pp)
    F.panel("b", family="M", plotted="Per-listener A1 and B1 partial Spearman rho, gradiometers, crossnobis, "
            f"overlap-corrected, in each of the 31 windows (columns, time = window centre); rows = the {gs['n_meg']} listeners, "
            "sorted by H1 mean (descending), same order in both facets; the right column of the A1 facet is each "
            "listener's H1 mean (the pre-specified test value); H1 (windows 10-14) outlined on A1 and H2 (windows "
            "12-16) on B1; one symmetric diverging scale over both facets and the H1 column; diamonds mark the "
            "listeners with MEG and EEG sensor data.", **b_out)
    for k, b in BOX.items():
        FL.letter4(fig, b[0], b[1], k)
    F.facts["boxes_mm"] = BOX
    F.facts["letter_zone_violations"] = FL.zone_check(fig, BOX)
    F.save(fig)


if __name__ == "__main__":
    main()
