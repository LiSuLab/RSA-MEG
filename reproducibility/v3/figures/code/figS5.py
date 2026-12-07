"""Supplementary Fig S5 -- crossnobis spatial spread vs number of detections (FIGURE_PLAN_FINAL: S5, pattern Sc).
For every Q2 crossnobis setting (covariance x radius x normalisation), the median spatial spread (SD) over detected
realisations with its CI against the number of detected realisations (sim/results/q2_pareto_<mod>.json).
Every plotted value is read at run time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import figlib as FL  # noqa: E402
import schematics  # noqa: E402

STEM = "FigS5"
LAYOUT = {
    "W": 180.0, "H": 58.0, "left": 13.0, "top": 9.0, "w": 33.0, "h": 34.0, "gap": 5.0, "mod_gap": 9.0,
    "ms": 3.0, "mew": 0.6, "elw": 0.5, "dodge": 0.22, "hdr_up": 5.0, "leg_dy": 10.5, "leg_h": 3.0,
}
NORM_METHOD = {"full": "M2", "diagonal": "M2d", "none": "M2e"}
NORM_LABEL = {"full": "full normalisation", "diagonal": "diagonal normalisation", "none": "no normalisation"}
MARKER = {"full": "s", "diagonal": "D", "none": "^"}


def main():
    F = FL.Fig(STEM, __file__, {"S5": "Sc"})
    L = LAYOUT
    sc = F.json(schematics.SIM_CONFIG)
    mods, sites = sc["q2"]["modalities"], sc["q2"]["sites"]
    Q = {m: F.json(FL.SIM / f"q2_pareto_{m}.json") for m in mods}
    ymax, nmax, dmax = 0.0, 0, 0  # lint: param (numerical constant, not data)
    for m in mods:
        assert not Q[m]["test_mode"]
        for s in sites:
            for st in Q[m]["fronts"][f"{s}|crossnobis"]["settings"]:
                nmax = max(nmax, st["n"])
                dmax = max(dmax, st["n_detected"])
                if st["sd_ci95"] is not None and st["sd_ci95"][1] is not None:
                    ymax = max(ymax, st["sd_ci95"][1])
    fig = FL.figure(L["W"], L["H"])
    out = {}
    j = 0
    norms = list(NORM_METHOD)
    for mi, m in enumerate(mods):
        x_mod = L["left"] + mi * (2 * L["w"] + L["gap"] + L["mod_gap"])
        FL.ftext(fig, x_mod + L["w"] + L["gap"] / 2, L["top"] - L["hdr_up"], m.upper(), ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
        for si, s in enumerate(sites):
            ax = FL.axes_mm(fig, x_mod + si * (L["w"] + L["gap"]), L["top"], L["w"], L["h"])
            facet = {"n_settings": 0, "n_without_detection": 0, "settings": []}
            for st in Q[m]["fronts"][f"{s}|crossnobis"]["settings"]:
                facet["n_settings"] += 1
                rec = {k: st[k] for k in ("covariance", "radius_mm", "normalisation", "n_detected", "n",
                                          "sd_median_detected", "sd_ci95")}
                facet["settings"].append(rec)
                if st["sd_median_detected"] is None or st["n_detected"] == 0:
                    facet["n_without_detection"] += 1
                    continue
                c = FL.COLOURS[NORM_METHOD[st["normalisation"]]]
                x = st["n_detected"] + (norms.index(st["normalisation"]) - 1) * L["dodge"]
                lo, hi = st["sd_ci95"]
                ax.errorbar(x, st["sd_median_detected"], yerr=[[st["sd_median_detected"] - lo], [hi - st["sd_median_detected"]]],
                            fmt=MARKER[st["normalisation"]], ms=L["ms"], mfc="white", mec=c, mew=L["mew"], ecolor=c,
                            elinewidth=L["elw"], capsize=0)
            ax.set_xlim(-L["dodge"] * 3, dmax + L["dodge"] * 3)
            ax.set_ylim(0, ymax)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.set_title(s, fontsize=FL.STYLE["fs_label"], pad=2.0)  # lint: layout
            ax.set_xlabel(f"detected realisations (of {nmax})")
            if j == 0:
                ax.set_ylabel("spatial spread, SD (mm)")
            FL.clean(ax, left=(j == 0))
            if j > 0:
                ax.set_yticklabels([])
            out[f"{m}|{s}"] = facet
            j += 1
    h = [Line2D([], [], ls="none", marker=MARKER[k], ms=L["ms"], mfc="white", mec=FL.COLOURS[v], mew=L["mew"],
                label=f"{v} ({NORM_LABEL[k]})") for k, v in NORM_METHOD.items()]
    axl = FL.axes_mm(fig, L["left"], L["top"] + L["h"] + L["leg_dy"], L["W"] - L["left"], L["leg_h"])
    axl.axis("off")
    axl.legend(handles=h, loc="center", ncol=3, fontsize=FL.STYLE["fs_tick"], handletextpad=0.3,
               columnspacing=1.5, borderaxespad=0)
    F.panel("S5", plotted="Each point is one Q2 crossnobis setting (inverse noise covariance x searchlight radius x "
                          "within-searchlight normalisation): x = number of detected realisations, y = median spatial "
                          "spread (SD) over the detected realisations with its bootstrap CI (q2_pareto sd_ci95).",
            conditions=f"mixed code, level {sc['q2']['level']}, {', '.join(sites)} patches of {sc['q2']['radius_mm']:g} mm, "
                       f"{sc['q2']['inverse']}; MEG and EEG",
            encodings={"colour and marker": "normalisation (full = M2, diagonal = M2d, none = M2e)",
                       "horizontal offset": f"{L['dodge']:g} detections per normalisation step, so that settings with "
                                            "equal counts stay visible"},
            x_axis=f"0 to the largest detection count over all settings ({dmax}); each setting has {nmax} realisations",
            per_facet=out, note="Settings with no detected realisation have no SD and are not drawn (count per facet).",
            source="sim/results/q2_pareto_<mod>.json fronts['<site>|crossnobis'].settings")
    F.save(fig)


if __name__ == "__main__":
    main()
