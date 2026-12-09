# figS11_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/figS11.py (md5 234547d523a27ad36f807dfae7fedab8); substitutions in figures/v4/code_m14/COPIES.json.
"""figS11.py -- EXEC-FIGD v4 Supplementary Fig S11 (180 x 120 mm), one M panel. FIG_SPEC_V4 r1 §4 FigS11 + S1 (MJ2, m6).
Group t (N = 12) per 50-ms window, gradiometers, for every method row (the stored t/<w> of each time course, so that
all rows share one unitless scale; K20): A1 block, B1 block, A2 block, model-free U1; one symmetric diverging scale;
cluster rectangles (FWER p < cfg alpha) from the stored clusters; H1 outline on the A1 block, H2 outline on the B1 block.
Per-channel F (mean over channels, descriptive, no t) is a separate one-row strip on its own grey sequential scale."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "FigS11"
W, H = 180.0, 120.0
L = {"lab_right": 47.0, "blk_x": 1.5, "x0": 48.5, "cw": 4.0, "top": 6.0, "rh": 5.0, "bgap": 2.6, "f_gap": 5.0,
     "cb_y": 104.0, "cb_h": 1.4, "rect_lw": 0.6, "out_lw": 0.8}
TC = "time_courses_meg"
BD = "baselines_and_decoding"
BLOCKS = [
    ("A1", "H1", [(FL.NAMES["RSAcorr"], TC, "olc/grad/prho_correlation_A1"),
                  (FL.NAMES["RSAxn"], TC, "olc/grad/prho_crossnobis_A1"),
                  (FL.NAMES["ENC"], BD, "grad/regr_A1_r_minus_null"),
                  (FL.NAMES["DEC"], BD, "grad/a1pc_ridge_r_minus_null"),
                  (FL.NAMES["GFP"], BD, "grad/gfp_prho_A1")]),
    ("B1", "H2", [(FL.NAMES["RSAcorr"], TC, "olc/grad/prho_correlation_B1"),
                  (FL.NAMES["RSAxn"], TC, "olc/grad/prho_crossnobis_B1"),
                  (FL.NAMES["ENC"], BD, "grad/regr_B1_r_minus_null"),
                  (FL.NAMES["DEC"], BD, "grad/manner_bacc_minus_chance_minus_null"),
                  (FL.NAMES["GFP"], BD, "grad/gfp_prho_B1")]),
    ("A2", None, [(FL.NAMES["RSAcorr"], TC, "olc/grad/prho_correlation_A2"),
                  (FL.NAMES["RSAxn"], TC, "olc/grad/prho_crossnobis_A2"),
                  (FL.NAMES["GFP"], BD, "grad/gfp_prho_A2")]),
    ("model-free", None, [("cross-validated ANOVA map (U1)", BD, "grad/u1_real")]),
]
GS_P = FL.GROUP / "group_sensor.json"
P11 = FL.PANELS / "FigS11"
CMAP_GREY = LinearSegmentedColormap.from_list("seq_grey", ["#f7f7f7", "#4d4d4d"])
F_NULL = 1.0  # lint: param (null expectation of an F statistic; not data)


def main():
    F = FL.Fig4(STEM, __file__, {"S11": "M"})
    gs = F.json(GS_P)
    alpha_cl = FL.cluster_alpha(F, "S11")
    F.key("S11", "cluster FWER level (caption)", alpha_cl, "cfg:stats/alpha/value",
          note="manuscript cfg token; figures/inputs/config_A.json")
    w = gs["windows"]
    nw = len(w)
    xc = FL.win_centres(w)
    rows = []
    for bname, hname, items in BLOCKS:
        for lab, sec, key in items:
            e = gs[sec][key]
            t = np.asarray(e["t"], float)
            assert len(t) == nw and e["n"] == gs["n_meg"], (key, e["n"])
            rows.append((bname, hname, lab, sec, key, t, e))
    vmax = float(max(np.nanmax(np.abs(r[5])) for r in rows))
    vfile = P11 / "figS11.values.json"
    fig = FL.figure(W, H)
    y = L["top"]
    fw = nw * L["cw"]
    out = {}
    ri_all = 0
    for bname, hname, items in BLOCKS:
        brows = [r for r in rows if r[0] == bname]
        bh = len(brows) * L["rh"]
        ax = FL.axes_mm(fig, L["x0"], y, fw, bh)
        M = np.stack([r[5] for r in brows])
        ax.imshow(M, cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest",
                  extent=(-0.5, nw - 0.5, len(brows) - 0.5, -0.5))
        for i, (_, _, lab, sec, key, t, e) in enumerate(brows):
            for wi in range(nw):
                F.key("S11", "cell t", float(t[wi]), FL.num_key(FL.GS_REL, [sec, key, "t", wi]))
            ncl = []
            for ci, cl in enumerate(e["clusters"]):
                if cl["p_fwer"] < alpha_cl:
                    ax.add_patch(Rectangle((cl["start_win"] - 0.5, i - 0.5), cl["end_win"] - cl["start_win"] + 1, 1,
                                           fill=False, ec=FL.STYLE["ink"], lw=L["rect_lw"]))
                    for f in ("start_ms", "end_ms", "p_fwer"):
                        F.key("S11", f"cluster {f}", cl[f], FL.num_key(FL.GS_REL, [sec, key, "clusters", ci, f]))
                    ncl.append({k: cl[k] for k in ("sign", "start_ms", "end_ms", "p_fwer")})
            FL.ftext(fig, L["lab_right"], y + (i + 0.5) * L["rh"], lab, ha="right", va="center",
                     fontsize=FL.STYLE["fs_tick"])
            out[f"{bname}|{key}"] = {"label": lab, "source": f"{FL.GS_REL}:{sec}/{key}/t", "clusters": ncl,
                                     "max_abs_t": float(np.nanmax(np.abs(t)))}
            ri_all += 1
        if hname is not None:
            idx = gs[f"{hname}_windows"]
            ax.add_patch(Rectangle((idx[0] - 0.5, -0.5), len(idx), len(brows), fill=False, ec=FL.STYLE["ink"],
                                   lw=L["out_lw"], ls=(0, (2.0, 1.2)), clip_on=False, zorder=4))
            ax.text(idx[0] - 0.5, -0.6, hname, ha="left", va="bottom", fontsize=FL.STYLE["fs_tick"])
            F.key("S11", f"{hname} outline start", w[idx[0]][0], FL.num_key(FL.GS_REL, ["windows", idx[0], 0]))
            F.key("S11", f"{hname} outline end", w[idx[-1]][1], FL.num_key(FL.GS_REL, ["windows", idx[-1], 1]))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(FL.STYLE["lw_thin"])
        FL.ftext(fig, L["blk_x"], y + bh / 2, bname, ha="left", va="center", fontsize=FL.STYLE["fs_label"],
                 fontweight="bold")
        y += bh + L["bgap"]
    # per-channel F strip (descriptive), own grey scale
    fy = y - L["bgap"] + L["f_gap"]
    fv = np.asarray(gs[BD]["grad/anova_F"]["mean_over_channels"], float)
    assert len(fv) == nw and gs[BD]["grad/anova_F"]["descriptive"] is True
    fmax = float(fv.max())
    fmin_scale = F_NULL           # F9 (lead ruling): grey scale from F's null expectation (1) to the data maximum
    f_extend = "min" if float(fv.min()) < fmin_scale else "neither"
    axf = FL.axes_mm(fig, L["x0"], fy, fw, L["rh"])
    axf.imshow(fv[None, :], cmap=CMAP_GREY, vmin=fmin_scale, vmax=fmax, aspect="auto", interpolation="nearest",
               extent=(-0.5, nw - 0.5, 0.5, -0.5))
    for wi in range(nw):
        F.key("S11", "F cell", float(fv[wi]), FL.num_key(FL.GS_REL, [BD, "grad/anova_F", "mean_over_channels", wi]))
    FL.ftext(fig, L["lab_right"], fy + L["rh"] / 2, FL.NAMES["Freal"], ha="right", va="center",
             fontsize=FL.STYLE["fs_tick"])
    tick_ms = [0, 200, 400]
    tpos = [int(np.flatnonzero(np.isclose(xc, t))[0]) for t in tick_ms]
    axf.set_xticks(tpos, labels=[f"{t:g}" for t in tick_ms])
    axf.set_yticks([])
    axf.tick_params(axis="x", width=FL.STYLE["lw_thin"], length=FL.STYLE["tick_len"], pad=1.0)
    for sp in axf.spines.values():
        sp.set_linewidth(FL.STYLE["lw_thin"])
    axf.set_xlabel("time (ms), window centre", labelpad=1.0)
    # colour bars (limits from the data: NEEDS_KEY, S1 m6)
    tt = FL.floor_sig(vmax, 2)
    cax = FL.axes_mm(fig, L["x0"], L["cb_y"], 48.0, L["cb_h"])
    ntxt = F.key("S11", f"N = {gs['n_meg']}", gs["n_meg"], FL.num_key(FL.GS_REL, ["n_meg"]))
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -vmax, vmax), f"group t, {ntxt}", ticks=[-tt, 0, tt],
            orientation="horizontal")
    F.nk("S11", "t colour limit", vmax, vfile, "vmax_t", derivation="max |t| over all 14 method rows")
    F.nk("S11", FL.minus(f"{-tt:g}") + " / " + f"{tt:g}", tt, vfile, "end_tick_t", derivation="vmax_t truncated to 2 "
         "significant digits")
    ft = FL.floor_sig(fmax, 2)
    caxf = FL.axes_mm(fig, L["x0"] + fw - 40.0, L["cb_y"], 40.0, L["cb_h"])
    FL.cbar(fig, caxf, FL.scalar_mappable(CMAP_GREY, fmin_scale, fmax), "per-channel F, mean over channels",
            ticks=[fmin_scale, ft], orientation="horizontal", extend=f_extend)
    F.nk("S11", f"{fmin_scale:g} (F scale start)", fmin_scale, vfile, "vmin_F",
         derivation="null expectation of F (constant 1); lead ruling F9: the grey scale starts at 1")
    F.nk("S11", "F colour limit", fmax, vfile, "vmax_F", derivation="max of grad/anova_F mean_over_channels")
    F.nk("S11", f"{ft:g}", ft, vfile, "end_tick_F", derivation="vmax_F truncated to 2 significant digits")
    FL.save_values(vfile, {"figure": "FigS11", "vmax_t": vmax, "end_tick_t": tt, "vmin_F": fmin_scale, "vmax_F": fmax,
                           "end_tick_F": ft, "F_data_min": float(fv.min()), "F_extend": f_extend,
                           "rows": out, "tick_ms": tick_ms})
    F.panel("S11", family="M", plotted=f"Group t (N = {gs['n_meg']}, gradiometers, overlap-corrected) per 50-ms window for each "
            "method row: A1 block (RSA with correlation and crossnobis distance, encoding model, decoding, GFP RDM), "
            "B1 block (the same with the B1 encoding model, manner decoding and the B1 GFP RDM), A2 block (RSA with "
            "both distances, GFP RDM) and the cross-validated ANOVA map (U1); one symmetric diverging scale; ink "
            "rectangles = two-sided sign-flip cluster-mass clusters with FWER p < 0.05; dashed outlines = H1 on the A1 "
            "block and H2 on the B1 block. Bottom strip: per-channel F averaged over channels (descriptive, no t), "
            "own grey scale from 1 (null expectation of F) to the data maximum.",
            f_scale={"vmin": fmin_scale, "vmax": fmax, "end_tick": ft, "data_min": float(fv.min()),
                     "extend": f_extend, "rule": "lead ruling F9: 1 to the data maximum"},
            t_scale={"vmax": vmax, "end_tick": tt, "rule": "shared symmetric t scale over all method rows (kept)"},
            rows=out, cluster_alpha=alpha_cl, values_file=FL.rel(vfile),
            names_rule="FIG_SPEC §1 real-data rows (codes by space; U1 named; encoding model without a code)")
    F.save(fig)


if __name__ == "__main__":
    main()
