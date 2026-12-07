"""Fig 2 -- simulation, Q1 (FIGURE_PLAN_FINAL): a S generator schematic; b C four-way outcomes;
c D paired peak-error differences against the variance map; d A group maps / threshold.
Every plotted value is read from v3 result files at run time; annotated numbers go through Fig.num()."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import figlib as FL  # noqa: E402
import schematics  # noqa: E402

STEM = "Fig2"
LAYOUT = {
    "W": 180.0, "H": 192.0, "a_top": 3.0, "a_h": 58.0,
    "b_top": 71.0, "b_left": 14.0, "b_w": 37.5, "b_gap": 4.6, "b_meg_h": 26.0, "b_eeg_gap": 3.2, "b_eeg_h": 12.0,
    "b_leg_top": 64.0,
    "c_top": 126.0, "c_left": 12.0, "c_w": 58.0, "c_h": 54.0,
    "d_top": 124.5, "d_left": 100.0, "d_col_w": 19.5, "d_row_h": 13.5, "d_hdr": 4.5, "d_cb_w": 1.6,
    "d_lab_dx": 1.0, "d_pe_dy": 0.8,
    "tint": 0.38, "bar_w": 0.74, "swarm_bin_mm": 2.5, "swarm_dx": 0.07, "col_half": 0.36, "ms": 2.2,
    "ms_edge": 0.5, "ring_lw": 1.0, "letter_x": 0.5,
}
CODES_LABEL = {"uniform": "uniform", "heterogeneous": "heterogeneous", "mixed": "mixed", "pure_pattern": "pure pattern"}


def tint(c, a):
    r = np.array(to_rgba(c)[:3])
    return tuple(1 - a * (1 - r))


def cells_E2(dn, mod):
    patches = list(dn[f"{mod}_E2_by_patch"].keys())
    codes = [c for c in dn[f"{mod}_E2_by_code_method"].keys() if c != "all"]
    return codes, patches


def panel_b(fig, F, cs, dn, mod, top, h, show_xlabels, ylabel, rtag):
    L = LAYOUT
    codes, patches = cells_E2(dn, mod)
    out = {}
    axes = []
    for j, code in enumerate(codes):
        ax = FL.axes_mm(fig, L["b_left"] + j * (L["b_w"] + L["b_gap"]), top, L["b_w"], h)
        axes.append(ax)
        out[code] = {}
        for i, m in enumerate(FL.METHOD_ORDER):
            agg = {k: 0 for k in ("n_realisations", "n_only_true", "n_true_plus_false", "n_only_false", "n_none")}
            for p in patches:
                c = cs["cells"][f"{mod}_{code}_{p}_E2|MNE|{m}|{rtag}|maxstat"]
                for k in agg:
                    agg[k] += c[k]
            assert agg["n_only_true"] + agg["n_true_plus_false"] + agg["n_only_false"] + agg["n_none"] == agg["n_realisations"]
            out[code][m] = agg
            col = FL.COLOURS[m]
            b0 = 0
            ax.bar(i, agg["n_only_true"], bottom=b0, width=L["bar_w"], color=col, lw=0)
            b0 += agg["n_only_true"]
            ax.bar(i, agg["n_true_plus_false"], bottom=b0, width=L["bar_w"], color=col, hatch="//////",
                   edgecolor="white", lw=0)
            b0 += agg["n_true_plus_false"]
            ax.bar(i, agg["n_only_false"], bottom=b0, width=L["bar_w"], color=tint(col, L["tint"]), lw=0)
            b0 += agg["n_only_false"]
            ax.bar(i, agg["n_realisations"], width=L["bar_w"], fill=False, edgecolor=FL.STYLE["hair"],
                   lw=FL.STYLE["lw_thin"])
        n = agg["n_realisations"]
        ax.set_xlim(-0.6, len(FL.METHOD_ORDER) - 0.4)  # lint: layout
        ax.set_ylim(0, n)
        ax.set_yticks([0, n // 2, n])
        FL.clean(ax, left=(j == 0))
        ax.set_xticks(range(len(FL.METHOD_ORDER)))
        ax.set_xticklabels(FL.METHOD_ORDER if show_xlabels else [], rotation=90)
        ax.tick_params(axis="x", length=0)
        if j == 0:
            ax.set_ylabel(ylabel)
        if show_xlabels is False:
            ax.set_title(CODES_LABEL.get(code, code.replace("_", " ")), fontsize=FL.STYLE["fs_label"], pad=1.5)  # lint: layout
    return out, axes, n


def main():
    F = FL.Fig(STEM, __file__, {"a": "S", "b": "C", "c": "D", "d": "A"})
    L = LAYOUT
    fig = FL.figure(L["W"], L["H"])
    # ---- a: schematic
    axa = FL.axes_mm(fig, 0, L["a_top"], L["W"], L["a_h"])
    sa = schematics.fig2a(axa, F, L["W"], L["a_h"])
    FL.letter(fig, L["letter_x"], 1.0, "a")  # lint: layout
    FL.ftext(fig, L["W"] - 0.5, 1.0, "schematic", ha="right", va="top", style="italic", color=FL.STYLE["ink2"],  # lint: layout
             fontsize=FL.STYLE["fs_tick"])
    F.panel("a", plotted="Generator schematic (design parameters only, not data): conditions and model, sites and patches, "
                         "four encoding codes, two-source and misspecification arms, amplitude conventions.",
            source="run files: sim/code/sim_config.json (md5 asserted = models.json config_md5), sim/results/models.json "
                   "(w_true, w_indep, misspec_rdm_spearman_rho_achieved; DV-B8), compute_plan.json, snr_levels.json; "
                   "layout redrawn from W-A make_figs.py:fig2a (config_A.json used for glyph layout only)",
            note="glyph colours are deterministic illustrations, labelled in the figure")
    # ---- b: four-way outcomes
    sc = F.json(schematics.SIM_CONFIG)
    rtag = f"{sc['methods']['searchlight_radius_mm']:g}"
    radii = [f"{r:g}" for r in sc["patch_radii_mm"]]
    cs_meg = F.json(FL.SIM / "cell_summary_meg.json")
    cs_eeg = F.json(FL.SIM / "cell_summary_eeg.json")
    dn = F.json(FL.SIMQC / "G2_DIGEST_NUMBERS.json")
    pf = F.json(FL.SIMQC / "PANEL_FACTCHECK.json")
    meg, axm, n_meg = panel_b(fig, F, cs_meg, dn, "meg", L["b_top"], L["b_meg_h"], False, "MEG\nrealisations", rtag)
    eeg, axe, n_eeg = panel_b(fig, F, cs_eeg, dn, "eeg", L["b_top"] + L["b_meg_h"] + L["b_eeg_gap"], L["b_eeg_h"], True,
                              "EEG\nrealisations", rtag)
    patches_b = list(dn["meg_E2_by_patch"].keys())
    r_cell = cs_meg["cells"][f"meg_{list(meg)[0]}_{patches_b[0]}_E2|MNE|U1|{rtag}|maxstat"]["n_realisations"]
    site_names = sorted({p.split("_")[0] for p in patches_b})
    FL.letter(fig, L["letter_x"], L["b_leg_top"], "b")
    # check true detections against the S-SIM fact check
    checks = {}
    for mod, d in (("meg", meg), ("eeg", eeg)):
        for code in d:
            for m in ("M1", "U1"):
                t = d[code][m]["n_only_true"] + d[code][m]["n_true_plus_false"]
                checks[f"{mod}|{code}|{m}"] = [t, pf[f"{mod}_item2_true_by_code"][code][m]]
                assert t == pf[f"{mod}_item2_true_by_code"][code][m], (mod, code, m)
        tot = {m: sum(d[c][m]["n_only_true"] + d[c][m]["n_true_plus_false"] for c in d) for m in FL.METHOD_ORDER}
        for m in FL.METHOD_ORDER:
            assert tot[m] == dn[f"{mod}_levels_det_true"]["E2"][m], (mod, m)
    grey = FL.STYLE["ink2"]
    handles = [Patch(fc=grey, lw=0, label="only true"),
               Patch(fc=grey, hatch="//////", ec="white", lw=0, label="true + false"),
               Patch(fc=tint(grey, L["tint"]), lw=0, label="only false"),
               Patch(fc="white", ec=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], label="none")]
    leg = fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=FL.STYLE["fs_tick"], handlelength=1.4,
                     handletextpad=0.4, columnspacing=1.0, borderaxespad=0,
                     bbox_to_anchor=(1 - 0.5 / L["W"], 1 - L["b_leg_top"] / L["H"]))
    F.panel("b", plotted="Four-way outcome per realisation (only true / true + false / only false / none) for the seven "
                         "methods, stacked per method; colour = method, fill style = outcome.",
            metric_definitions={"true detection": "only true + true + false (SYNTHESIS F1)",
                                "outcome": "suprathreshold clusters at the null-calibrated group threshold: a cluster "
                                           "is true when its peak lies inside the truth region (point-spread "
                                           "half-maximum region plus source patch), any other cluster false",
                                "truth rule (run config)": sc["outcomes"]["truth"]},
            conditions=f"MNE inverse, middle source energy (E2), {rtag}-mm searchlight, max-statistic thresholds; each "
                       f"code pools the {len(patches_b)} site x radius cells ({', '.join(site_names)} x "
                       f"{' and '.join(radii)} mm) x {r_cell} realisations",
            n={"MEG per code": n_meg, "EEG per code": n_eeg},
            rows="MEG main row; EEG inset row (same layout, shorter axis)",
            counts={"meg": meg, "eeg": eeg},
            checks="true-detection sums equal PANEL_FACTCHECK item2 (M1, U1 per code) and G2_DIGEST meg/eeg_levels_det_true.E2 "
                   "(all seven methods)")
    # ---- c: paired peak-error differences vs U1
    ple = F.json(FL.SIM / "fig2c_ple_meg.json")
    hq = F.json(FL.SIM / "H_Q1_verdict.json")
    codes, patches = cells_E2(dn, "meg")
    hq_code = hq["condition"]["code"]
    ax = FL.axes_mm(fig, L["c_left"], L["c_top"], L["c_w"], L["c_h"])
    meths = ["M1", "M2", "M2d", "M2e"]
    hq_method = [k[len("p_a_"):-len("_less")] for k in hq if k.startswith("p_a_") and k != "p_a_U1_less"][0]
    assert hq_method == "M2"
    ifg15 = f"IFG_{max(sc['patch_radii_mm']):g}"
    assert ifg15 in patches
    pairs_info = {}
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
        assert abs(np.median(d) - dnp["ple_geo_diff_median_ipsi"]) < 1e-3, m  # lint: param (float tolerance)
        n_hq_ipsi = int(is_hq.sum())
        if m == hq_method:
            assert n_hq_ipsi == hq["n_ipsilateral_pairs"], (n_hq_ipsi, hq["n_ipsilateral_pairs"])
            F.num("c", "ringed points", n_hq_ipsi, FL.SIM / "H_Q1_verdict.json", "n_ipsilateral_pairs",
                  note="rings drawn on the M2-U1 column only; count recomputed from fig2c_ple_meg.json and asserted equal")
        pairs_info[m] = {"n_pairs": int(len(d)), "median_mm": float(np.median(d)), "n_H_Q1_ringed": n_hq_ipsi,
                         "n_IFG15_pairs": int(is_ifg.sum()), "dn_ci": dnp["ple_geo_diff_ci"]}
        # deterministic beeswarm
        binw = L["swarm_bin_mm"]
        bins = np.round(d / binw).astype(int)
        xoff = np.zeros(len(d))
        for bval in np.unique(bins):
            idx = np.flatnonzero(bins == bval)
            idx = idx[np.lexsort((~is_hq[idx], ~is_ifg[idx]))]
            k = len(idx)
            dx = min(L["swarm_dx"], 2 * L["col_half"] / max(k, 1))
            offs = (np.arange(k) - (k - 1) / 2) * dx
            xoff[idx] = offs
        col = FL.COLOURS[m]
        for sel, fc, ec, lw, z in ((~is_ifg & ~is_hq, tint(col, L["tint"]), col, L["ms_edge"], 2),
                                   (is_ifg & ~is_hq, col, col, L["ms_edge"], 3),
                                   (~is_ifg & is_hq, tint(col, L["tint"]), FL.STYLE["ink"], L["ring_lw"], 4),
                                   (is_ifg & is_hq, col, FL.STYLE["ink"], L["ring_lw"], 5)):
            ax.scatter(i + xoff[sel], d[sel], s=L["ms"] ** 2, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        med = dnp["ple_geo_diff_median_ipsi"]
        lo, hi = dnp["ple_geo_diff_ci"]
        ax.plot([i - L["col_half"], i + L["col_half"]], [med, med], color=FL.STYLE["ink"], lw=FL.STYLE["lw_max"], zorder=6)
        ax.plot([i + L["col_half"] + 0.06, i + L["col_half"] + 0.06], [lo, hi], color=FL.STYLE["ink"],  # lint: layout
                lw=FL.STYLE["lw_max"], zorder=6, clip_on=False)
        F.num("c", f"n = {dnp['n_both_ipsi']}", dnp["n_both_ipsi"], FL.SIMQC / "G2_DIGEST_NUMBERS.json",
              f"meg_E2_paired/all/{m}-U1/n_both_ipsi")
        F.num("c", "median line", med, FL.SIMQC / "G2_DIGEST_NUMBERS.json", f"meg_E2_paired/all/{m}-U1/ple_geo_diff_median_ipsi",
              note="drawn as the horizontal black line (not as text)")
        F.num("c", "CI bar", [lo, hi], FL.SIMQC / "G2_DIGEST_NUMBERS.json", f"meg_E2_paired/all/{m}-U1/ple_geo_diff_ci",
              note="drawn as the vertical black bar right of each column (not as text)")
    ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=1)
    ax.set_xticks(range(len(meths)))
    ax.set_xticklabels([f"{m}−U1\nn = {dn['meg_E2_paired']['all'][m + '-U1']['n_both_ipsi']}" for m in meths])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(meths) - 0.4)  # lint: layout
    ax.set_ylabel("Peak error, method − variance map (mm)")
    FL.clean(ax)
    gk = FL.STYLE["ink2"]
    h = [Line2D([], [], ls="", marker="o", ms=L["ms"], mfc=tint(gk, L["tint"]), mec=gk, mew=L["ms_edge"],
                label="other patches"),
         Line2D([], [], ls="", marker="o", ms=L["ms"], mfc=gk, mec=gk, mew=L["ms_edge"], label=ifg15.replace("_", "-")),
         Line2D([], [], ls="", marker="o", ms=L["ms"], mfc="white", mec=FL.STYLE["ink"], mew=L["ring_lw"],
                label=f"H_Q1 pairs ({hq_method}−U1, {hq_code})"),
         Line2D([], [], color=FL.STYLE["ink"], lw=FL.STYLE["lw_max"], label="median, 95% CI")]  # lint: quote (CI level of the G2 digest ple_geo_diff_ci; sim_config outcomes text)
    ax.legend(handles=h, loc="upper left", fontsize=FL.STYLE["fs_tick"], handletextpad=0.6, borderaxespad=0.2,
              labelspacing=0.3, bbox_to_anchor=(0.0, 1.04))  # lint: layout
    FL.letter(fig, L["letter_x"], L["c_top"] - 2.0, "c")  # lint: layout
    F.num("c", ifg15.replace("_", "-"), ifg15, FL.SIMQC / "G2_DIGEST_NUMBERS.json", "meg_E2_by_patch (patch key)")
    dice = {m: dn["meg_E2_by_code_method"]["all"][m] for m in ("M1", "U1", "U3")}
    F.panel("c", plotted="Per-realisation paired difference in geodesic peak localisation error (method minus variance map U1), "
                         "for correlation RSA (M1), full-normalisation crossnobis (M2), diagonal (M2d) and unnormalised (M2e) "
                         "crossnobis; one dot per realisation in which both maps detected with an ipsilateral peak.",
            metric_definitions={"peak error": "geodesic distance (fsaverage white) from the map's peak vertex to the nearest "
                                              "patch vertex; contralateral peaks censored (excluded here)",
                                "difference": "method minus U1 on the same realisation; > 0 = method peak farther"},
            conditions=f"MEG, MNE, middle source energy (E2), all {len(codes)} codes and {len(patches)} patches, "
                       f"{rtag}-mm searchlight",
            encodings={"filled dots": f"{ifg15} realisations", "black ring": f"the {hq['n_ipsilateral_pairs']} "
                       f"same-hemisphere H_Q1 pairs ({hq_method} minus U1, {hq_code} code), drawn in the "
                       f"{hq_method}-U1 column only; ring edge {L['ring_lw']:g} pt, as in the key", "black line + bar":
                       "median and 95% CI (G2_DIGEST, bootstrap over pairs)"},  # lint: quote (CI level of ple_geo_diff_ci)
            pair_counts={m: dn["meg_E2_paired"]["all"][f"{m}-U1"]["n_both_ipsi"] for m in meths},
            medians_mm={m: dn["meg_E2_paired"]["all"][f"{m}-U1"]["ple_geo_diff_median_ipsi"] for m in meths},
            ci95_mm={m: dn["meg_E2_paired"]["all"][f"{m}-U1"]["ple_geo_diff_ci"] for m in meths},
            computed_check=pairs_info,
            h_q1={"verdict": hq["verdict"], "p_a_U1_less": hq["p_a_U1_less"], "p_method": hq["p_method"],
                  "median_diff_mm_ipsilateral": hq["median_diff_mm_ipsilateral"], "n_ipsilateral_pairs": hq["n_ipsilateral_pairs"],
                  "n_both_detect": hq["n_both_detect"], "n_zero_diff": hq["n_zero_diff"]},
            legend_sentence_values={"dice_mean_det": {m: dice[m]["dice_mean_det"] for m in dice},
                                    "precision_median_det": {m: dice[m]["precision_median_det"] for m in dice},
                                    "source": "G2_DIGEST meg_E2_by_code_method.all.<m>.{dice_mean_det,precision_median_det} "
                                              "(DV-B9, added after the pilot)"},
            n_axis_texts="n under each column = G2_DIGEST meg_E2_paired.all.<m>-U1.n_both_ipsi (recomputed here from "
                         "fig2c_ple_meg.json and asserted equal)")
    # ---- d: maps / threshold
    mj = F.json(FL.SIM / "fig2d_maps_meg.json")
    mz = F.npz(FL.SIM / "fig2d_maps_meg.npz")
    assert FL.md5(FL.SIM / "fig2d_maps_meg.npz") == mj["npz_md5"]
    FL.fsavg(F)
    cells = sorted(mj["cells"].keys(), key=lambda c: (c.split("|")[0], c.split("|")[1] != "uniform"))
    show = ["U1", "M1", "M2", "M2d"]
    thr_meg = F.json(FL.SIM / "thresholds_meg.json")["thresholds"]

    def sel_ratio(c, m):
        t = mj["cells"][c]["thresholds"][m]
        assert np.isclose(t, thr_meg[f"{mj['kernel']}|{m}|{rtag}"]), (c, m)
        return np.asarray(mz[f"{c}|selected|{m}"], float) / t

    ratios = [sel_ratio(c, m) for c in cells for m in show]
    vmax = float(max(np.nanmax(r) for r in ratios))
    d_left, d_top = L["d_left"], L["d_top"] + L["d_hdr"]
    for j, m in enumerate(show):
        FL.ftext(fig, d_left + (j + 0.5) * L["d_col_w"], L["d_top"], m, ha="center", va="top",  # lint: layout
                 fontsize=FL.STYLE["fs_label"], fontweight="bold", color=FL.STYLE["ink"])
    sentinel = None
    pe_shown = {}
    n_supra = {}
    for i, c in enumerate(cells):
        patch, code, lev = c.split("|")
        truth = np.asarray(mz[f"{c}|truth"], bool)
        F.num("d", patch.replace("_", "-"), c, FL.SIM / "fig2d_maps_meg.json", "cells (key)")
        # M2 peak error of the selected (median) realisation; the contralateral sentinel is never printed
        pe = mj["cells"][c]["selected_M2_ple_geo_mm"]
        if sentinel is None:
            sentinel = F.json(schematics.SIM_CONFIG)["outcomes"]["ple_cross_hemisphere_geodesic_mm"]
        pe_txt = "contralateral" if pe >= sentinel else f"{pe:.0f} mm"
        pe_shown[c] = F.num("d", pe_txt, pe, FL.SIM / "fig2d_maps_meg.json", f"cells/{c}/selected_M2_ple_geo_mm",
                            note="sentinel (sim_config outcomes/ple_cross_hemisphere_geodesic_mm) shown as 'contralateral'")
        y_mid = d_top + (i + 0.5) * L["d_row_h"]  # lint: layout
        FL.ftext(fig, d_left - L["d_lab_dx"], y_mid, f"{patch.replace('_', '-')}\n{CODES_LABEL.get(code, code)}",
                 ha="right", va="bottom", fontsize=FL.STYLE["fs_tick"])
        FL.ftext(fig, d_left - L["d_lab_dx"], y_mid + L["d_pe_dy"], f"M2 peak error\n{pe_shown[c]}", ha="right", va="top",
                 fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        for j, m in enumerate(show):
            ax = FL.axes_mm(fig, d_left + j * L["d_col_w"], d_top + i * L["d_row_h"], L["d_col_w"], L["d_row_h"])
            v = sel_ratio(c, m)
            n_supra[f"{c}|{m}"] = int((v >= 1).sum())
            FL.brain(ax, "lh", v, FL.CMAP_SEQ, 0, vmax, mask=v > 0, outline_sets=[truth, v >= 1],
                     outline_styles=[{"color": FL.STYLE["ink"]}, {"color": "white", "ls": FL.SURF["dash"]}])
    cb_y = d_top + len(cells) * L["d_row_h"] + 1.5  # lint: layout
    cax2 = FL.axes_mm(fig, d_left + 1.0, cb_y, len(show) * L["d_col_w"] - 2.0, L["d_cb_w"])  # lint: layout
    tk = [0, 1, FL.floor_sig(vmax, 2)]
    FL.cbar(fig, cax2, FL.scalar_mappable(FL.CMAP_SEQ, 0, vmax), "group map / threshold (median-error realisation)",
            ticks=tk, orientation="horizontal")
    F.num("d", f"{tk[-1]}", vmax, FL.SIM / "fig2d_maps_meg.npz",
          "max over cells x {U1,M1,M2,M2d} of '<cell>|selected|<m>' / fig2d_maps_meg.json cells/<cell>/thresholds/<m>",
          note="colour-bar end tick (truncated to 2 significant digits, inside the range)")
    FL.letter(fig, d_left - 18.0, L["d_top"] - 1.5, "d")  # lint: layout
    sel = {c: {"selected_r": mj["cells"][c]["selected_r"], "n_realisations": mj["cells"][c]["n_realisations"],
               "selected_M2_ple_geo_mm_shown_as": pe_shown[c], "thresholds": mj["cells"][c]["thresholds"]} for c in cells}
    F.panel("d", plotted="Left-hemisphere lateral views (fsaverage inflated) of each method's group statistic map in the "
                         "selected realisation (the one whose M2 peak error equals the cell median; fig2d_maps_meg.json "
                         "rule) divided by that method's null-calibrated threshold (fig2d_maps_meg.npz "
                         "'<cell>|selected|<method>' / fig2d_maps_meg.json cells/<cell>/thresholds/<method>, asserted equal "
                         "to thresholds_meg.json).",
            selection_rule=mj["rule"], n_suprathreshold_vertices=n_supra,
            conditions=f"{' and '.join(sorted({c.split('|')[0].replace('_', '-') for c in cells}))} only, "
                       f"{' and '.join(sorted({CODES_LABEL.get(c.split('|')[1], c.split('|')[1]) for c in cells}))} codes, "
                       f"MEG, MNE, middle source energy (E2), as exported (fig2d_maps_meg.json cells); "
                       f"{ifg15.replace('_', '-')} has no exported map; methods {', '.join(show)} (the other exported "
                       "methods are not shown, per FIGURE_PLAN_FINAL)",
            encodings={"black outline": "truth region as stored in fig2d_maps_meg.npz '<cell>|truth' (group point-spread "
                                        "half-maximum region united with the morphed patch; sim_config outcomes/truth). This "
                                        "is the only point-spread information shown; no PSF map is drawn or computed.",
                       "white dashed outline": "ratio >= 1 (suprathreshold vertices of that realisation's map)",
                       "grey": f"faces with fewer than {FL.SURF['face_min_vertices']} vertices with a value > 0 (see rendering)",
                       "grey row-label lines (M2 peak error)": "geodesic peak-location error of M2 in the selected realisation (the "
                                                 "realisation at the cell's lower-median M2 peak error; "
                                                 "fig2d_maps_meg.json cells/<cell>/selected_M2_ple_geo_mm); a peak in the "
                                                 "right hemisphere is labelled 'contralateral' (stored as a sentinel "
                                                 "distance, never printed)"},
            colour_scale={"maps": [0, vmax], "vmax_rule": f"maximum ratio over all {len(ratios)} method maps shown "
                                                          "(data-derived)"},
            n=f"one realisation per cell (selected from {'/'.join(sorted({str(mj['cells'][c]['n_realisations']) for c in cells}))}); "
              "thresholds per method in fig2d_maps_meg.json",
            per_cell=sel, rendering=f"{FL.RENDER_RULE}; "
                                    f"rasterised at {FL.STYLE['dpi_raster']} dpi inside the PDF",
            point_spread_source="fig2d_maps_meg.npz '<cell>|truth' (stored v3 file; also holds '<cell>|psfmean', not drawn)")
    F.notes.append(f"Fig 2d colour-scale maximum (data-derived) = {vmax:.3f}")
    F.save(fig, extra={"schematic": sa, "fig2b_true_detection_checks": checks})


if __name__ == "__main__":
    main()
