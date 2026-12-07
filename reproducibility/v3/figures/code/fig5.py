"""Fig 5 -- story data, methods side by side (FIGURE_PLAN_FINAL): a L method evidence time courses (RSA x 2 distances,
feature regression, decoding, GFP-RDM, U1/F); b D common permutation scale (DV-C13; U1/F in a separate model-free
facet); c M HuBERT layer x time (both distances; A1 reference row).
Every plotted value is read from v3 result files at run time; annotated numbers go through Fig.num()."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "Fig5"
LAYOUT = {
    "W": 180.0, "H": 150.0, "letter_x": 0.5,
    "a_top": 10.5, "a_left": 15.0, "a_w": 20.5, "a_h": 15.0, "a_gap": 7.0, "a_vgap": 12.0, "a_mf_gap": 8.0,
    "a_leg_x": 40.0, "a_leg_y": 0.6,
    "b_top": 68.0, "b_lab_right": 37.5, "b_cov_x": 45.0, "b_ax_x": [52.5, 79.5], "b_ax_w": 23.0, "b_row": 3.1,
    "b_ax_top": 74.0, "b_free_gap": 13.0, "b_hdr_dy": 1.2, "b_jit": 0.26, "b_ms": 1.7, "b_mean_h": 0.38, "b_xlab_dy": 4.2,
    "c_top": 68.0, "c_left": 117.0, "c_w": 48.0, "c_h": 26.0, "c_vgap": 15.0, "c_ref_gap": 0.8, "c_ref_h": 2.0,
    "c_cb_gap": 2.0, "c_cb_w": 1.6,
    "sem_alpha": 0.22, "bar_frac": 0.1, "rect_lw": 0.6,
}
# (row, model, result key family) for panel a
A_METHODS = [
    ("rsa_cn", "RSA crossnobis", "M2"), ("rsa_corr", "RSA correlation", "M1"), ("regr", "feature regression", "U2"),
    ("dec", "decoding", "DEC"), ("gfp", "GFP-RDM", "GFP"),
]
FIG3B_COLOUR = {"rsa_crossnobis": "M2", "rsa_correlation": "M1", "regr": "U2", "decoding": "DEC", "gfp": "GFP",
                "u1": "U1", "F": "F"}
FIG3B_LABEL = {"rsa_crossnobis": "RSA crossnobis", "rsa_correlation": "RSA correlation", "regr": "feature regression",
               "decoding": "decoding", "gfp": "GFP-RDM", "u1": "U1 variance", "F": "F (per channel)"}


def a_entry(gs, model, fam, dec_key):
    tc, bd = gs["time_courses_meg"], gs["baselines_and_decoding"]
    if fam == "rsa_cn":
        return tc[f"olc/grad/prho_crossnobis_{model}"], f"time_courses_meg/olc/grad/prho_crossnobis_{model}", "partial ρ"
    if fam == "rsa_corr":
        return tc[f"olc/grad/prho_correlation_{model}"], f"time_courses_meg/olc/grad/prho_correlation_{model}", "partial ρ"
    if fam == "regr":
        return bd[f"grad/regr_{model}_r_minus_null"], f"baselines_and_decoding/grad/regr_{model}_r_minus_null", "r − null"
    if fam == "dec":
        return bd[f"grad/{dec_key}"], f"baselines_and_decoding/grad/{dec_key}", "score − null"
    return bd[f"grad/gfp_prho_{model}"], f"baselines_and_decoding/grad/gfp_prho_{model}", "partial ρ"


def panel_a(fig, F, gs, L, alpha_cl):
    w = gs["windows"]
    xc = FL.win_centres(w)
    hyp = gs["hypotheses"]
    rows = [("H1", hyp["H1/olc/crossnobis"]["model"]), ("H2", hyp["H2/olc/crossnobis"]["model"])]
    plan = gs.get("analysis_plan", {})
    dec_keys = {"H1": "a1pc_ridge_r_minus_null", "H2": "manner_bacc_minus_chance_minus_null"}
    out = {}
    for ri, (H, model) in enumerate(rows):
        wins = hyp[f"{H}/olc/crossnobis"]["windows_ms"]
        for ci, (fam, lab, ck) in enumerate(A_METHODS):
            ax = FL.axes_mm(fig, L["a_left"] + ci * (L["a_w"] + L["a_gap"]), L["a_top"] + ri * (L["a_h"] + L["a_vgap"]),
                            L["a_w"], L["a_h"])
            d, fld, ylab = a_entry(gs, model, fam, dec_keys[H])
            m, se = np.asarray(d["mean"], float), np.asarray(d["sem"], float)
            c = FL.COLOURS[ck]
            ax.axvspan(wins[0][0], wins[-1][1], color=FL.STYLE["span"], lw=0, zorder=0)
            ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
            ax.fill_between(xc, m - se, m + se, color=c, alpha=L["sem_alpha"], lw=0)
            ax.plot(xc, m, color=c, lw=FL.STYLE["lw_data"])
            ax.set_xlim(w[0][0], w[-1][1])
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + (hi - lo) * L["bar_frac"])
            dr = FL.cluster_bars(ax, d["clusters"], w, hi + (hi - lo) * L["bar_frac"] / 2, c, alpha_cl)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            title = lab if fam != "dec" else ("decoding (A1 PCs)" if H == "H1" else "decoding (manner)")
            ax.set_title(f"{title}\n{ylab}", fontsize=FL.STYLE["fs_tick"], pad=2)
            if ci == 0:
                ax.set_ylabel(f"{model} ({H})", fontsize=FL.STYLE["fs_label"], fontweight="bold")
            if ri == len(rows) - 1:
                ax.set_xlabel("time (ms)")
            FL.clean(ax)
            out[f"{H}|{fam}"] = {"source": f"group_sensor.json:{fld}", "n": d["n"], "n_signs": d["n_signs"],
                                 "clusters_drawn": dr, "role": d.get("role")}
    # model-free facets: U1 and F (no model)
    x0 = L["a_left"] + len(A_METHODS) * (L["a_w"] + L["a_gap"]) - L["a_gap"] + L["a_mf_gap"]
    bd = gs["baselines_and_decoding"]
    for ri, (key, lab, ck) in enumerate([("grad/u1_real", "U1 variance map", "U1"), ("grad/anova_F", "F (per channel)", "F")]):
        ax = FL.axes_mm(fig, x0, L["a_top"] + ri * (L["a_h"] + L["a_vgap"]), L["a_w"], L["a_h"])
        d = bd[key]
        c = FL.COLOURS[ck]
        ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
        ax.set_xlim(w[0][0], w[-1][1])
        if "mean" in d:
            m, se = np.asarray(d["mean"], float), np.asarray(d["sem"], float)
            ax.fill_between(xc, m - se, m + se, color=c, alpha=L["sem_alpha"], lw=0)
            ax.plot(xc, m, color=c, lw=FL.STYLE["lw_data"])
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + (hi - lo) * L["bar_frac"])
            dr = FL.cluster_bars(ax, d["clusters"], w, hi + (hi - lo) * L["bar_frac"] / 2, c, alpha_cl)
            ylab = "split-half cov."
        else:
            ax.plot(xc, np.asarray(d["mean_over_channels"], float), color=c, lw=FL.STYLE["lw_data"])
            dr = []
            ylab = "mean F"
        ax.set_xlim(w[0][0], w[-1][1])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.set_title(f"{lab}\n{ylab}", fontsize=FL.STYLE["fs_tick"], pad=2)
        if ri == 1:
            ax.set_xlabel("time (ms)")
        FL.clean(ax)
        out[key] = {"source": f"group_sensor.json:baselines_and_decoding/{key}", "clusters_drawn": dr,
                    "descriptive": d.get("descriptive", False)}
    FL.ftext(fig, x0, L["a_top"] - 6.5, "model-free", ha="left", va="top", fontsize=FL.STYLE["fs_tick"],  # lint: layout
             color=FL.STYLE["ink2"], style="italic")
    hk = [Patch(fc=FL.STYLE["ink2"], ec=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], label="positive cluster"),
          Patch(fc="white", ec=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], label="negative cluster"),
          Patch(fc=FL.STYLE["span"], lw=0, label="H1 / H2 window")]
    fig.legend(handles=hk, loc="upper left", ncol=len(hk), frameon=False, fontsize=FL.STYLE["fs_tick"], handleheight=0.5,  # lint: layout
               columnspacing=1.5, borderaxespad=0, bbox_to_anchor=(L["a_leg_x"] / L["W"], 1 - L["a_leg_y"] / L["H"]))
    return out


def method_family(m):
    for k in ("rsa_crossnobis", "rsa_correlation", "regr", "decoding", "gfp", "u1", "F"):
        if m.startswith(k):
            return k
    raise KeyError(m)


def row_label(m):
    fam = method_family(m)
    parts = m.split("_")
    win = parts[-1]
    mdl = parts[-2] if fam not in ("u1", "F") else ""
    if fam == "decoding":
        mdl = "A1 PCs" if "a1pc" in m else "manner"
    return f"{FIG3B_LABEL[fam]} {mdl} {win}".replace("  ", " ")


def panel_b(fig, F, f3, L):
    """Rows = methods; columns: covariate set, gradiometers, EEG. Model rows share one z axis; model-free rows
    (U1, F) sit in their own facet with their own axis."""
    mods = [m for m in ("grad", "eeg") if m in f3]
    assert mods == ["grad", "eeg"] and f3["grad"]["methods"] == f3["eeg"]["methods"]
    meths = f3["grad"]["methods"]
    mf = F.json(FL.V / "real" / "models" / "MODELS_FROZEN.json")
    covs = mf["analysis_plan"]["covariates"]
    assert covs == F.json(FL.V / "real" / "models" / "analysis_plan_v1.json")["covariates"]
    cov_text = {"rsa_crossnobis": f"{len(covs)} RDMs", "rsa_correlation": f"{len(covs)} RDMs",
                "gfp": f"{len(covs)} RDMs", "regr": "none", "decoding": "none", "u1": "none", "F": "none"}
    F.num("b", f"{len(covs)} RDMs", covs, FL.V / "real" / "models" / "MODELS_FROZEN.json", "analysis_plan/covariates",
          note="covariate RDMs partialled out of RSA and GFP-RDM (model_layer.stat_for, covariates=True)")
    free = [m for m in meths if method_family(m) in ("u1", "F")]
    fam_order = ["rsa_crossnobis", "rsa_correlation", "regr", "decoding", "gfp"]
    model = sorted([m for m in meths if m not in free], key=lambda m: (fam_order.index(method_family(m)), m.split("_")[-1]))
    free = sorted(free, key=lambda m: (["u1", "F"].index(method_family(m)), m.split("_")[-1]))
    out = {mod: {} for mod in mods}
    tops = [L["b_ax_top"], L["b_ax_top"] + len(model) * L["b_row"] + L["b_free_gap"]]
    for gi, (grp, gname) in enumerate(((model, "model-based"), (free, "model-free"))):
        top = tops[gi]
        h = len(grp) * L["b_row"]
        zs = np.concatenate([np.asarray(f3[mod]["z_per_participant"][m], float) for mod in mods for m in grp])
        pad = (zs.max() - zs.min()) * 0.05  # lint: layout
        xlim = (min(zs.min(), 0) - pad, zs.max() + pad)
        FL.ftext(fig, L["b_lab_right"], top - L["b_hdr_dy"], gname, ha="right", va="bottom",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
        if gi == 0:
            FL.ftext(fig, L["b_cov_x"], top - L["b_hdr_dy"], "covariates", ha="center", va="bottom",
                     fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        for ri, m in enumerate(grp):
            y_mm = top + (ri + 0.5) * L["b_row"]  # lint: layout
            FL.ftext(fig, L["b_lab_right"], y_mm, row_label(m), ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
            FL.ftext(fig, L["b_cov_x"], y_mm, cov_text[method_family(m)], ha="center", va="center",
                     fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        for mi, mod in enumerate(mods):
            g = f3[mod]
            ax = FL.axes_mm(fig, L["b_ax_x"][mi], top, L["b_ax_w"], h)
            ax.axvline(0, color=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], zorder=0)
            for ri, m in enumerate(grp):
                c = FL.COLOURS[FIG3B_COLOUR[method_family(m)]]
                z = np.asarray(g["z_per_participant"][m], float)
                order = np.argsort(np.argsort(z))
                ys = ri + (order / max(len(z) - 1, 1) - 0.5) * 2 * L["b_jit"]  # lint: layout
                ax.plot(z, ys, ls="none", marker="o", ms=L["b_ms"], mfc="white", mec=c, mew=FL.STYLE["lw_thin"], zorder=2)
                mz = g["z_mean"][m]
                assert abs(mz - z.mean()) < 1e-9  # lint: param (float tolerance)
                ax.plot([mz, mz], [ri - L["b_mean_h"], ri + L["b_mean_h"]], color=c, lw=FL.STYLE["lw_max"] * 2,
                        solid_capstyle="butt", zorder=3)
                out[mod][m] = {"z_mean": mz, "n": len(z), "n_positive": int((z > 0).sum()),
                               "covariates": cov_text[method_family(m)]}
            ax.set_ylim(len(grp) - 0.5, -0.5)  # lint: layout
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xlim(*xlim)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            for k in range(1, len(grp)):
                ax.axhline(k - 0.5, color=FL.STYLE["span"], lw=FL.STYLE["lw_thin"], zorder=0)  # lint: layout
            if gi == 0:
                FL.ftext(fig, L["b_ax_x"][mi] + L["b_ax_w"] / 2, top - L["b_hdr_dy"],
                         f"{'gradiometers' if mod == 'grad' else 'EEG'} (N = {g['n']})", ha="center", va="bottom",
                         fontsize=FL.STYLE["fs_label"])
                F.num("b", f"N = {g['n']}", g["n"], FL.GROUP / "group_fig3b.json", f"{mod}/n")
            FL.clean(ax)
        FL.ftext(fig, (L["b_ax_x"][0] + L["b_ax_x"][-1] + L["b_ax_w"]) / 2, top + h + L["b_xlab_dy"],
                 "z vs common permutation null (per listener; bar = mean)", ha="center", va="top",
                 fontsize=FL.STYLE["fs_label"])
    return out, f3


def panel_c(fig, F, th, gs, L, alpha_cl):
    w = th["windows"]
    assert w == gs["windows"]
    xc = FL.win_centres(w)
    step = xc[1] - xc[0]
    layers = th["theory_models"]["C"]["rdms"]
    mats, refs = {}, {}
    for dist in ("crossnobis", "correlation"):
        mats[dist] = np.asarray(th["C_layer_time_panel"][f"olc/grad/{dist}"]["group_mean"], float)
        refs[dist] = np.asarray(gs["time_courses_meg"][f"olc/grad/prho_{dist}_A1"]["mean"], float)
        assert mats[dist].shape == (len(layers), len(xc))
    vmax = float(max(max(np.abs(mats[d]).max(), np.abs(refs[d]).max()) for d in mats))
    out = {}
    ext = [xc[0] - step / 2, xc[-1] + step / 2]
    for di, dist in enumerate(("crossnobis", "correlation")):
        top = L["c_top"] + di * (L["c_h"] + L["c_ref_h"] + L["c_ref_gap"] + L["c_vgap"])
        axr = FL.axes_mm(fig, L["c_left"], top, L["c_w"], L["c_ref_h"])
        axr.imshow(refs[dist][None, :], aspect="auto", cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax,
                   extent=[ext[0], ext[1], 0, 1], interpolation="nearest")
        axr.set_xticks([])
        axr.set_yticks([0.5])  # lint: layout
        axr.set_yticklabels(["A1"])
        axr.set_title(f"{dist} distance", fontsize=FL.STYLE["fs_label"], pad=2)
        for s in axr.spines.values():
            s.set_visible(False)
        ax = FL.axes_mm(fig, L["c_left"], top + L["c_ref_h"] + L["c_ref_gap"], L["c_w"], L["c_h"])
        ax.imshow(mats[dist], aspect="auto", cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax, origin="lower",
                  extent=[ext[0], ext[1], -0.5, len(layers) - 0.5], interpolation="nearest")  # lint: layout
        nsig = 0
        for li, lay in enumerate(layers):
            tc = th["time_courses_meg"][f"olc/grad/prho_{dist}_{lay}"]
            assert np.allclose(np.round(np.asarray(tc["mean"], float), 5), mats[dist][li], atol=1e-5)  # lint: param
            for cl in tc["clusters"]:
                if cl["p_fwer"] < alpha_cl:
                    x0 = xc[cl["start_win"]] - step / 2
                    x1 = xc[cl["end_win"]] + step / 2
                    ax.add_patch(Rectangle((x0, li - 0.5), x1 - x0, 1, fill=False, ec=FL.STYLE["ink"], lw=L["rect_lw"]))  # lint: layout
                    nsig += 1
                    out.setdefault(dist, []).append({"layer": lay, "sign": cl["sign"], "start_ms": cl["start_ms"],
                                                     "end_ms": cl["end_ms"], "p_fwer": cl["p_fwer"]})
        for cl in gs["time_courses_meg"][f"olc/grad/prho_{dist}_A1"]["clusters"]:
            if cl["p_fwer"] < alpha_cl:
                x0 = xc[cl["start_win"]] - step / 2
                x1 = xc[cl["end_win"]] + step / 2
                axr.add_patch(Rectangle((x0, 0), x1 - x0, 1, fill=False, ec=FL.STYLE["ink"], lw=L["rect_lw"]))
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([str(int(l.split("L")[-1])) if i % 2 == 0 else "" for i, l in enumerate(layers)])
        ax.set_ylabel("HuBERT layer")
        ax.set_xlabel("time (ms)")
        FL.clean(ax)
        out.setdefault(dist, out.get(dist, []))
    cax = FL.axes_mm(fig, L["c_left"] + L["c_w"] + L["c_cb_gap"], L["c_top"] + L["c_ref_h"] + L["c_ref_gap"], L["c_cb_w"],
                     L["c_h"])
    tk = [-np.floor(vmax * 100) / 100, 0, np.floor(vmax * 100) / 100]  # lint: param (ticks at 2 decimals, inside)
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -vmax, vmax), "group-mean partial ρ", ticks=tk)
    F.num("c", "/".join(FL.minus(f"{v:g}") for v in tk), vmax, FL.GROUP / "group_theory_models.json",
          "max |C_layer_time_panel group_mean| and |A1 mean| over both distances (colour limit); ticks truncated")
    return out, vmax


def main():
    F = FL.Fig(STEM, __file__, {"a": "L", "b": "D", "c": "M"})
    L = LAYOUT
    fig = FL.figure(L["W"], L["H"])
    gs = F.json(FL.GROUP / "group_sensor.json")
    alpha_cl = FL.cluster_alpha(F, "a")
    a_out = panel_a(fig, F, gs, L, alpha_cl)
    FL.letter(fig, L["letter_x"], 1.0, "a")  # lint: layout
    F.panel("a", plotted=f"Gradiometer time courses (overlap-corrected, {gs['windows'][0][1] - gs['windows'][0][0]}-ms windows "
                         "plotted at their centres) of each "
                         "method's group-mean evidence +/- 1 SEM across listeners: RSA partial rho with crossnobis and "
                         "correlation distance, feature (encoding) regression r minus its permutation-null mean, decoding "
                         "score minus null (A1: ridge r on A1 PCs; B1: manner balanced accuracy minus chance minus null), "
                         "and the GFP-RDM partial rho; top row A1 (H1 window shaded), bottom row B1 (H2 window shaded). "
                         "Right: model-free U1 (split-half covariance, mean +/- SEM) and mean per-channel F (descriptive, "
                         "no SEM, no test).", n=gs["n_meg"],
            encodings={"colour": "method (one colour per method; M2 green, M1 blue, U2 violet, decoding red, GFP grey, "
                                 "U1 orange, F dark grey)",
                       "bars": f"two-sided sign-flip cluster-mass clusters with FWER p < {alpha_cl:g}; one bar per "
                               "cluster (spans that touch or overlap are split at the midpoint with a gap); filled = "
                               "positive, open = negative"},
            note="each facet has its own y-axis (different units)", per_facet=a_out)
    f3 = F.json(FL.GROUP / "group_fig3b.json")
    b_out, f3 = panel_b(fig, F, f3, L)
    FL.letter(fig, L["letter_x"], L["b_top"] - 5.0, "b")  # lint: layout
    F.panel("b", plotted="Each listener's z score per method (rows) on a common permutation scale: z = (observed - null "
                         "mean) / null SD, the null built from the same per-playback word-type block relabelling for every "
                         "method (DV-C7/DV-C13); thick vertical bar = mean over listeners. Columns: covariate set, "
                         "gradiometers, EEG. Model rows share one z axis; model-free U1 and F sit in a separate facet with "
                         "their own z axis.",
            n={m: f3[m]["n"] for m in ("grad", "eeg")}, subjects={m: f3[m]["subjects"] for m in ("grad", "eeg")},
            n_perm={m: f3[m]["n_perm"] for m in ("grad", "eeg")}, role=f3["grad"]["role"],
            permutation=f3["grad"]["permutation"], z_means=b_out,
            covariate_set_column={"RSA (both distances) and GFP-RDM": "the frozen covariate RDMs (partial Spearman rho; "
                                                                      "MODELS_FROZEN.json analysis_plan/covariates)",
                                  "feature regression, decoding": "none", "U1, F": "none (model-free)"},
            descriptive="gradiometers and EEG both descriptive (group_fig3b.json role)")
    th = F.json(FL.GROUP / "group_theory_models.json")
    alpha_c = FL.cluster_alpha(F, "c")
    c_out, vmax = panel_c(fig, F, th, gs, L, alpha_c)
    FL.letter(fig, L["c_left"] - 10.0, L["b_top"] - 5.0, "c")  # lint: layout
    lat = th["C_layer_latency"]
    F.panel("c", plotted="Group-mean partial rho (gradiometers, overlap-corrected) of each HuBERT-base hidden layer "
                         f"(rows 0-{len(th['theory_models']['C']['rdms']) - 1}) per window, for crossnobis (top) and correlation (bottom) distance; the strip above "
                         "each matrix is the A1 model on the same colour scale.",
            model=th["theory_models"]["C"]["label"], colour_limit=vmax,
            encodings={"black rectangles": f"two-sided sign-flip cluster-mass clusters with FWER p < {alpha_c:g} for "
                                           "that layer (or A1)", "colour": "diverging, centred at 0"},
            clusters=c_out, layer_latency=lat)
    F.save(fig)


if __name__ == "__main__":
    main()
