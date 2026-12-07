"""Fig 3 -- simulation, Q2 settings trade-off (FIGURE_PLAN_FINAL): a Sc Pareto fronts (RDM fidelity vs spatial
spread; marker = normalisation, shade = bootstrap front frequency); b I marginal main effects with 95 % CIs.
Every plotted value is read from sim/results/q2_pareto_{meg,eeg}.json at run time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import figlib as FL  # noqa: E402
import schematics  # noqa: E402

STEM = "Fig3"
LAYOUT = {
    "W": 180.0, "H": 124.0, "letter_x": 0.5,
    "a_top": 14.0, "a_left": 12.0, "a_w": 36.0, "a_h": 36.0, "a_gap": 7.5, "a_leg_top": 1.5, "a_leg2_top": 5.5,
    "b_top": 63.0, "b_left": 12.0, "b_w": 23.5, "b_h": 20.0, "b_gap": 3.0, "b_vgap": 5.0, "b_mod_gap": 9.0,
    "b_hdr": 9.0, "b_mod_hdr": 4.5, "ms": 3.2, "ms_b": 2.6, "mew": 0.6, "front_lw": 0.6, "lab_dx": 1.5, "lab_dy": 0.0,
    "off": 0.13, "cap": 0.0, "elw": 0.6,
}
MARKER = {"correlation (M1)": "o", "full": "s", "diagonal": "D", "none": "^"}
NORM_LABEL = {"correlation (M1)": "correlation", "full": "full normalisation", "diagonal": "diagonal normalisation",
              "none": "no normalisation"}
NORM_METHOD = {"correlation (M1)": "M1", "full": "M2", "diagonal": "M2d", "none": "M2e"}
SITE_MARKER = {"HG": "o", "STG": "s"}
FAMILY_COLOUR = {"M1": FL.COLOURS["M1"], "crossnobis": FL.COLOURS["XN"]}  # XN: neutral assigned to no method
FAMILY_LABEL = {"M1": "M1 correlation RSA", "crossnobis": "crossnobis (pooled over normalisation)"}


def tint(c, f):
    r = np.array(to_rgba(c)[:3])
    return tuple(1 - f * (1 - r))


def panel_a(fig, F, Q, mods, sites, L):
    out = {}
    j = 0
    axes = []
    for mod in mods:
        q = Q[mod]
        for site in sites:
            x0 = L["a_left"] + j * (L["a_w"] + L["a_gap"])
            ax = FL.axes_mm(fig, x0, L["a_top"], L["a_w"], L["a_h"])
            axes.append(ax)
            facet = {}
            for fam in ("M1", "crossnobis"):
                key = f"{site}|{fam}"
                st = q["fronts"][key]["settings"]
                n_none = 0
                for s in st:
                    if s["sd_median_detected"] is None or s["fidelity_model_mean"] is None:
                        n_none += 1
                        continue
                    c = FL.COLOURS[NORM_METHOD[s["normalisation"]]]
                    f = s["bootstrap_front_frequency"]
                    ax.plot(s["sd_median_detected"], s["fidelity_model_mean"], ls="none",
                            marker=MARKER[s["normalisation"]], ms=L["ms"], mfc=tint(c, f), mec=c, mew=L["mew"],
                            zorder=3 if s["on_front"] else 2)
                fr = sorted([s for s in st if s["on_front"] and s["sd_median_detected"] is not None],
                            key=lambda s: s["sd_median_detected"])
                ax.plot([s["sd_median_detected"] for s in fr], [s["fidelity_model_mean"] for s in fr],
                        color=FAMILY_COLOUR[fam], lw=L["front_lw"], zorder=1)
                facet[fam] = {"n_settings": len(st), "n_not_plotted_no_detection": n_none,
                              "front": [{k: s[k] for k in ("index", "covariance", "radius_mm", "normalisation",
                                                           "sd_median_detected", "fidelity_model_mean",
                                                           "bootstrap_front_frequency", "n_detected")} for s in fr]}
            ax.set_title(f"{mod.upper()}, {site}-{int(q['_q2_radius'])}", fontsize=FL.STYLE["fs_label"])
            ax.set_xlabel("spatial spread, SD (mm)")
            if j == 0:
                ax.set_ylabel("RDM fidelity (Spearman ρ)")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            FL.clean(ax)
            out[f"{mod}|{site}"] = facet
            j += 1
    # legend
    handles = [Line2D([], [], ls="none", marker=MARKER[n], ms=L["ms"], mfc=FL.COLOURS[NORM_METHOD[n]],
                      mec=FL.COLOURS[NORM_METHOD[n]], label=f"{NORM_METHOD[n]} ({NORM_LABEL[n]})")
               for n in MARKER]
    handles += [Line2D([], [], color=FAMILY_COLOUR[f], lw=L["front_lw"], label=f"front, {FAMILY_LABEL[f].split(' (')[0]}")
                for f in FAMILY_COLOUR]
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=FL.STYLE["fs_tick"],
               bbox_to_anchor=(L["a_left"] / L["W"], 1 - L["a_leg_top"] / L["H"]), handletextpad=0.3,
               columnspacing=1.0, borderaxespad=0)
    grey = FL.STYLE["ink2"]
    h2 = [Line2D([], [], ls="none", marker="o", ms=L["ms"], mfc=tint(grey, f), mec=grey, mew=L["mew"], label=lab)
          for f, lab in ((0, "white fill: never on the Pareto front in the bootstrap"),
                         (1, "full fill: on the front in every bootstrap resample (shade = front frequency)"))]
    fig.legend(handles=h2, loc="upper left", ncol=len(h2), frameon=False, fontsize=FL.STYLE["fs_tick"],
               bbox_to_anchor=(L["a_left"] / L["W"], 1 - L["a_leg2_top"] / L["H"]), handletextpad=0.3,
               columnspacing=1.0, borderaxespad=0)
    return out, axes


def panel_b(fig, F, Q, mods, sites, covs, L):
    metrics = [("fidelity_model", "RDM fidelity (ρ)"), ("sd", "SD (mm)")]
    factors = [("normalisation", "normalisation"), ("radius_mm", "searchlight radius (mm)"),
               ("covariance", "noise covariance")]
    out = {}
    top = L["b_top"] + L["b_hdr"]
    grid = {}
    for mi, mod in enumerate(mods):
        q = Q[mod]
        FL.ftext(fig, L["b_left"] + mi * (3 * (L["b_w"] + L["b_gap"]) + L["b_mod_gap"]), L["b_top"] + L["b_mod_hdr"],
                 mod.upper(), ha="left", va="top", fontsize=FL.STYLE["fs_label"], fontweight="bold")
        for fi, (fac, flab) in enumerate(factors):
            x0 = L["b_left"] + mi * (3 * (L["b_w"] + L["b_gap"]) + L["b_mod_gap"]) + fi * (L["b_w"] + L["b_gap"])
            for ri, (met, mlab) in enumerate(metrics):
                ax = FL.axes_mm(fig, x0, top + ri * (L["b_h"] + L["b_vgap"]), L["b_w"], L["b_h"])
                grid.setdefault((mod, ri), []).append(ax)
                fams = ["crossnobis"] if fac == "normalisation" else ["M1", "crossnobis"]
                ref = q["fronts"][f"{sites[0]}|crossnobis"]["main_effects"][fac]
                if fac == "radius_mm":
                    levels = sorted(ref.keys(), key=float)
                    ticklabs = [f"{float(v):g}" for v in levels]
                elif fac == "covariance":
                    levels = [c for c in covs if c in ref]
                    ticklabs = [c[:3] for c in levels]
                else:
                    levels = [n for n in MARKER if n in ref]
                    ticklabs = [NORM_METHOD[n] for n in levels]
                series = [(s, f) for s in sites for f in fams]
                offs = (np.arange(len(series)) - (len(series) - 1) / 2) * L["off"]
                for k, (site, fam) in enumerate(series):
                    me = q["fronts"][f"{site}|{fam}"]["main_effects"][fac]
                    xs, ys = [], []
                    for li, lev in enumerate(levels):
                        e = me[lev][met]
                        if e["mean"] is None:
                            continue
                        c = FL.COLOURS[NORM_METHOD[lev]] if fac == "normalisation" else FAMILY_COLOUR[fam]
                        xv = li + offs[k]
                        ax.errorbar(xv, e["mean"], yerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]],
                                    fmt=SITE_MARKER[site], ms=L["ms_b"], color=c, mfc=c if site == sites[0] else "white",
                                    mec=c, mew=L["mew"], elinewidth=L["elw"], capsize=L["cap"])
                        xs.append(xv)
                        ys.append(e["mean"])
                        out.setdefault(f"{mod}|{site}|{fam}|{fac}|{lev}", {})[met] = e
                    if fac == "radius_mm":
                        ax.plot(xs, ys, color=FAMILY_COLOUR[fam], lw=FL.STYLE["lw_thin"], zorder=0)
                ax.set_xticks(range(len(levels)))
                ax.set_xticklabels(ticklabs if ri == len(metrics) - 1 else [])
                ax.set_xlim(-0.5, len(levels) - 0.5)  # lint: layout
                if ri == len(metrics) - 1:
                    ax.set_xlabel(flab)
                if fi == 0:
                    ax.set_ylabel(mlab)
                FL.clean(ax)
    for (mod, ri), axs in grid.items():
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
        for k, a in enumerate(axs):
            a.set_ylim(lo, hi)
            a.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if k:
                a.tick_params(labelleft=False)
    key = FL.STYLE["ink2"]  # shape key in text grey, so it is not read as the crossnobis colour
    handles = [Line2D([], [], ls="none", marker=SITE_MARKER[s], ms=L["ms_b"], mfc=key if s == sites[0] else "white",
                      mec=key, mew=L["mew"], label=f"{s}-{int(Q[mods[0]]['_q2_radius'])}") for s in sites]
    handles += [Line2D([], [], color=FAMILY_COLOUR[f], marker="o", ms=L["ms_b"], lw=FL.STYLE["lw_thin"], label=FAMILY_LABEL[f])
                for f in FAMILY_COLOUR]
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=FL.STYLE["fs_tick"],
               bbox_to_anchor=(L["b_left"] / L["W"], 1 - L["b_top"] / L["H"]), handletextpad=0.3, columnspacing=1.0,
               borderaxespad=0)
    return out


def main():
    F = FL.Fig(STEM, __file__, {"a": "Sc", "b": "I"})
    L = LAYOUT
    fig = FL.figure(L["W"], L["H"])
    sc = F.json(schematics.SIM_CONFIG)
    mods = sc["q2"]["modalities"]
    sites = sc["q2"]["sites"]
    covs = sc["q2"]["covariances"]
    Q = {}
    for mod in mods:
        Q[mod] = F.json(FL.SIM / f"q2_pareto_{mod}.json")
        assert not Q[mod]["test_mode"]
        Q[mod]["_q2_radius"] = sc["q2"]["radius_mm"]
    a_out, axes = panel_a(fig, F, Q, mods, sites, L)
    FL.letter(fig, L["letter_x"], 1.0, "a")  # lint: layout
    nb = Q[mods[0]]["n_boot_front"]
    F.num("a", "shade", nb, FL.SIM / f"q2_pareto_{mods[0]}.json", "n_boot_front (bootstrap fronts behind the shade)")
    F.panel("a", plotted="Each Q2 setting (inverse noise covariance x searchlight radius x within-searchlight normalisation) "
                         "as one point: x = median spatial spread (SD) over detected realisations, y = mean RDM fidelity "
                         "(Spearman rho between the searchlight RDM at the patch centre and the true model RDM) over "
                         "realisations. Lines join the settings on the Pareto front (lower SD, higher fidelity) of each "
                         "family (M1; crossnobis over all three normalisations).",
            encodings={"colour": "method (M1 blue; crossnobis full M2 green, diagonal M2d magenta, none M2e yellow)",
                       "marker": "normalisation (redundant with colour)",
                       "front lines": f"M1 front blue; crossnobis front near-black neutral {FL.COLOURS['XN']}",
                       "fill shade": "bootstrap front frequency (white = never on the front, full colour = always; "
                                     f"{nb} bootstrap resamples of realisations)",
                       "front details": "covariance, radius and normalisation of every front setting are listed "
                                        "in per_facet"},
            conditions=f"mixed code, level {sc['q2']['level']}, {', '.join(sites)} patches of {sc['q2']['radius_mm']:g} mm, "
                       f"{sc['q2']['inverse']}, {sc['q2']['R']} realisations; MEG and EEG",
            note="No single optimal setting is declared (q2_pareto note, spec 3.8).", per_facet=a_out,  # lint: quote (spec section number)
            source=[f"sim/results/q2_pareto_{m}.json fronts/<site>|<family>/settings" for m in mods])
    b_out = panel_b(fig, F, Q, mods, sites, covs, L)
    FL.letter(fig, L["letter_x"], L["b_top"], "b")
    F.panel("b", plotted="Marginal means (markers) and 95 % bootstrap CIs over realisations (bars) of RDM fidelity and "  # lint: quote (CI level of the q2_pareto ci95 fields; q2_pareto main_effects_definition)
                         "spatial spread (SD) per level of each Q2 factor, averaged over the other factors, per site and "
                         "family (q2_pareto main_effects; FIX-B9).",
            encodings={"filled marker": f"{sites[0]}", "open marker": f"{sites[1]}",
                       "colour": "normalisation column: M2 / M2d / M2e colours; other columns: M1 (blue) and crossnobis "
                                 f"pooled over normalisations (near-black neutral {FL.COLOURS['XN']}, assigned to no method; "
                                 "validated in palette_validation.json)",
                       "site key": "marker shape keys drawn in text grey"},
            definition=Q[mods[0]]["main_effects_definition"], values=b_out,
            source=[f"sim/results/q2_pareto_{m}.json fronts/<site>|<family>/main_effects" for m in mods])
    F.save(fig)


if __name__ == "__main__":
    main()
