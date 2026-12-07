"""Supplementary Fig S4 -- outcome composition for the dSPM kernel, the two-source arm and the misspecified model
(FIGURE_PLAN_FINAL: S4, pattern C). Counts per method from sim/results/cell_summary_<mod>.json (maxstat inference,
main searchlight radius); arm settings from sim/code/sim_config.json. Every plotted value is read at run time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import figlib as FL  # noqa: E402
import schematics  # noqa: E402

STEM = "FigS4"
LAYOUT = {
    "W": 180.0, "H": 116.0, "left": 14.0, "letter_dx": 0.0,
    "d_top": 13.0, "d_w": 37.5, "d_gap": 4.6, "d_meg_h": 24.0, "d_eeg_gap": 3.0, "d_eeg_h": 11.0,
    "lo_top": 74.0, "t_w": 30.0, "t_gap": 4.0, "m_left": 95.0, "m_w": 38.0, "m_gap": 4.0, "lo_h": 24.0,
    "hdr_up": 8.5, "leg_up": 1.2, "tint": 0.38, "bar_w": 0.74, "pair_gap": 0.25, "leg2_dy": 8.0, "leg2_h": 3.0,
}
CODES_LABEL = {"uniform": "uniform", "heterogeneous": "heterogeneous", "mixed": "mixed", "pure_pattern": "pure pattern"}
FOUR = ("n_only_true", "n_true_plus_false", "n_only_false", "n_none")
TWO = ("n_both", "n_strong_only", "n_weak_only", "n_neither")


def tint(c, a):
    r = np.array(to_rgba(c)[:3])
    return tuple(1 - a * (1 - r))


def four_bar(ax, x, agg, col, L):
    b0 = 0
    ax.bar(x, agg["n_only_true"], bottom=b0, width=L["bar_w"], color=col, lw=0)
    b0 += agg["n_only_true"]
    ax.bar(x, agg["n_true_plus_false"], bottom=b0, width=L["bar_w"], color=col, hatch="//////", edgecolor="white", lw=0)
    b0 += agg["n_true_plus_false"]
    ax.bar(x, agg["n_only_false"], bottom=b0, width=L["bar_w"], color=tint(col, L["tint"]), lw=0)
    ax.bar(x, agg["n_realisations"], width=L["bar_w"], fill=False, edgecolor=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])


def two_bar(ax, x, c, col, L):
    b0 = 0
    for k, style in zip(TWO[:3], ({"color": col}, {"color": tint(col, L["tint"])},
                                   {"color": col, "hatch": "xxxx", "edgecolor": "white"})):
        v = c[k] or 0
        ax.bar(x, v, bottom=b0, width=L["bar_w"], lw=0, **style)
        b0 += v
    ax.bar(x, c["n_realisations"], width=L["bar_w"], fill=False, edgecolor=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])


def main():
    F = FL.Fig(STEM, __file__, {"S4": "C"})
    L = LAYOUT
    sc = F.json(schematics.SIM_CONFIG)
    rad = sc["methods"]["searchlight_radius_mm"]
    rtag = f"{rad:g}"
    CS = {m: F.json(FL.SIM / f"cell_summary_{m}.json")["cells"] for m in ("meg", "eeg")}
    dn = F.json(FL.SIMQC / "G2_DIGEST_NUMBERS.json")
    fig = FL.figure(L["W"], L["H"])
    out = {"dSPM": {}, "two_source": {}, "misspec": {}}
    # ---- dSPM: 7 methods x 4 codes, all patches, level E2 (as Fig 2b, MNE replaced by dSPM)
    kern = "dSPM"
    FL.ftext(fig, L["left"] - L["letter_dx"], L["d_top"] - L["hdr_up"], f"{kern} kernel: all patches, level E2",
             ha="left", va="bottom", fontsize=FL.STYLE["fs_label"], fontweight="bold")
    for mod, top, h, xl in (("meg", L["d_top"], L["d_meg_h"], False),
                            ("eeg", L["d_top"] + L["d_meg_h"] + L["d_eeg_gap"], L["d_eeg_h"], True)):
        patches = list(dn[f"{mod}_E2_by_patch"].keys())
        codes = [c for c in dn[f"{mod}_E2_by_code_method"].keys() if c != "all"]
        out["dSPM"][mod] = {}
        for j, code in enumerate(codes):
            ax = FL.axes_mm(fig, L["left"] + j * (L["d_w"] + L["d_gap"]), top, L["d_w"], h)
            out["dSPM"][mod][code] = {}
            for i, m in enumerate(FL.METHOD_ORDER):
                agg = {k: 0 for k in ("n_realisations",) + FOUR}
                for p in patches:
                    c = CS[mod][f"{mod}_{code}_{p}_E2|{kern}|{m}|{rtag}|maxstat"]
                    for k in agg:
                        agg[k] += c[k]
                assert sum(agg[k] for k in FOUR) == agg["n_realisations"]
                out["dSPM"][mod][code][m] = agg
                four_bar(ax, i, agg, FL.COLOURS[m], L)
            n = agg["n_realisations"]
            ax.set_xlim(-0.6, len(FL.METHOD_ORDER) - 0.4)  # lint: layout
            ax.set_ylim(0, n)
            ax.set_yticks([0, n // 2, n])
            FL.clean(ax, left=(j == 0))
            ax.set_xticks(range(len(FL.METHOD_ORDER)))
            ax.set_xticklabels(FL.METHOD_ORDER if xl else [], rotation=90)
            ax.tick_params(axis="x", length=0)
            if j == 0:
                ax.set_ylabel(f"{mod.upper()}\nrealisations")
            if not xl:
                ax.set_title(CODES_LABEL.get(code, code), fontsize=FL.STYLE["fs_label"], pad=1.5)  # lint: layout
    h4 = [Patch(facecolor=FL.STYLE["ink2"], label="only true"),
          Patch(facecolor=FL.STYLE["ink2"], hatch="//////", edgecolor="white", label="true + false"),
          Patch(facecolor=tint(FL.STYLE["ink2"], L["tint"]), label="only false"),
          Patch(facecolor="white", edgecolor=FL.STYLE["hair"], label="none")]
    fig.legend(handles=h4, loc="upper right", ncol=4, fontsize=FL.STYLE["fs_tick"], handlelength=1.4,
               bbox_to_anchor=(1.0, 1 - (L["d_top"] - L["hdr_up"] - L["leg_up"]) / L["H"]), borderaxespad=0.2,
               columnspacing=1.0, handletextpad=0.4)  # lint: layout
    # ---- two-source arm
    ts = sc["arms"]["two_source"]
    st, wk = ts["strong"], ts["weak"]
    FL.ftext(fig, L["left"] - L["letter_dx"], L["lo_top"] - L["hdr_up"], "Two-source arm", ha="left", va="bottom",
             fontsize=FL.STYLE["fs_label"], fontweight="bold")
    for j, mod in enumerate(ts["modalities"]):
        ax = FL.axes_mm(fig, L["left"] + j * (L["t_w"] + L["t_gap"]), L["lo_top"], L["t_w"], L["lo_h"])
        out["two_source"][mod] = {}
        notes = set()
        for i, m in enumerate(FL.METHOD_ORDER):
            c = CS[mod][f"{mod}_twosource|{ts['inverse']}|{m}|{rtag}|maxstat"]
            vals = [c[k] for k in TWO if c[k] is not None]
            assert sum(vals) == c["n_realisations"]
            out["two_source"][mod][m] = {k: c[k] for k in TWO + ("n_realisations", "n_any_false_cluster",
                                                                   "weak_detection_evaluable")}
            if not c["weak_detection_evaluable"]:
                notes.add(c.get("weak_detection_note", "weak source not evaluable"))
            two_bar(ax, i, c, FL.COLOURS[m], L)
        n = c["n_realisations"]
        ax.set_xlim(-0.6, len(FL.METHOD_ORDER) - 0.4)  # lint: layout
        ax.set_ylim(0, n)
        ax.set_yticks([0, n])
        FL.clean(ax, left=(j == 0))
        ax.set_xticks(range(len(FL.METHOD_ORDER)))
        ax.set_xticklabels(FL.METHOD_ORDER, rotation=90)
        ax.tick_params(axis="x", length=0)
        ax.set_title(mod.upper() + ("\n(weak source not evaluable)" if notes else ""), fontsize=FL.STYLE["fs_label"],
                     pad=1.5)  # lint: layout
        if j == 0:
            ax.set_ylabel("realisations")
        if notes:
            out["two_source"][mod]["_note"] = sorted(notes)
    h2 = [Patch(facecolor=FL.STYLE["ink2"], label="both"),
          Patch(facecolor=tint(FL.STYLE["ink2"], L["tint"]), label="strong only"),
          Patch(facecolor=FL.STYLE["ink2"], hatch="xxxx", edgecolor="white", label="weak only"),
          Patch(facecolor="white", edgecolor=FL.STYLE["hair"], label="neither")]
    axl = FL.axes_mm(fig, L["left"], L["lo_top"] + L["lo_h"] + L["leg2_dy"], 2 * L["t_w"] + L["t_gap"], L["leg2_h"])
    axl.axis("off")
    axl.legend(handles=h2, loc="center left", ncol=4, fontsize=FL.STYLE["fs_tick"], handlelength=1.2,
               borderaxespad=0, columnspacing=0.8, handletextpad=0.3)  # lint: layout
    # ---- misspecified model
    ms = sc["arms"]["misspec"]
    site = f"{ms['site']}_{ms['radius_mm']:g}"
    FL.ftext(fig, L["m_left"], L["lo_top"] - L["hdr_up"],
             f"Misspecified model RDM ({CODES_LABEL[ms['code']]}, {site.replace('_', '-')}, {ms['level']})",
             ha="left", va="bottom", fontsize=FL.STYLE["fs_label"], fontweight="bold")
    for j, mod in enumerate(ms["modalities"]):
        cells = CS[mod]
        base = f"{mod}_{ms['code']}_{site}_{ms['level']}"
        mis_methods = [m for m in FL.METHOD_ORDER if f"{base}|{ms['inverse']}|{m}mis|{rtag}|maxstat" in cells]
        ax = FL.axes_mm(fig, L["m_left"] + j * (L["m_w"] + L["m_gap"]), L["lo_top"], L["m_w"], L["lo_h"])
        out["misspec"][mod] = {}
        ticks, labels = [], []
        for i, m in enumerate(mis_methods):
            for k, suffix in enumerate(("", "mis")):
                c = cells[f"{base}|{ms['inverse']}|{m}{suffix}|{rtag}|maxstat"]
                agg = {kk: c[kk] for kk in ("n_realisations",) + FOUR}
                assert sum(agg[kk] for kk in FOUR) == agg["n_realisations"]
                x = i * 2 + k + i * L["pair_gap"]
                four_bar(ax, x, agg, FL.COLOURS[m], L)
                ticks.append(x)
                labels.append(f"{m} true" if not suffix else f"{m} misspec.")
                out["misspec"][mod][f"{m}{suffix}"] = agg
        n = agg["n_realisations"]
        ax.set_xlim(-0.6, ticks[-1] + 0.6)  # lint: layout
        ax.set_ylim(0, n)
        ax.set_yticks([0, n])
        FL.clean(ax, left=(j == 0))
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=90)
        ax.tick_params(axis="x", length=0)
        ax.set_title(mod.upper(), fontsize=FL.STYLE["fs_label"], pad=1.5)  # lint: layout
        if j == 0:
            ax.set_ylabel("realisations")
    F.panel("S4", plotted="Stacked counts of realisations per method. Top: four-way detection outcome with the dSPM "
                          "kernel, summed over all patches at level E2, per encoding code (MEG; EEG row below). Bottom "
                          "left: two-source arm outcome. Bottom right: four-way outcome with the true model RDM and with "
                          "the misspecified model RDM (methods that use a model RDM).",
            encodings={"four-way (top, bottom right)": "solid = only true clusters; hatched = true + false clusters; "
                                                       "light = only false clusters; empty = no cluster",
                       "two-source (bottom left)": "solid = both sources detected; light = strong source only; "
                                                   "cross-hatched = weak source only; empty = neither (weak-source credit "
                                                   "needs a cluster peak in the weak-exclusive region)",
                       "colour": "method"},
            settings={"dSPM": f"maxstat inference, {rtag}-mm searchlight", "two_source": ts, "misspec": ms},
            counts=out,
            sources={"counts": "sim/results/cell_summary_<mod>.json cells['<cell>|<kernel>|<method>|<radius>|maxstat']",
                     "patches_and_codes": "sim/qc/ssim_g3/G2_DIGEST_NUMBERS.json <mod>_E2_by_patch, "
                                          "<mod>_E2_by_code_method (keys only)"},
            note="dSPM U1 kept its round-1 threshold (G2 digest section 9); EEG two-source weak-source detection is not "
                 "evaluable (cell weak_detection_evaluable = false).")
    F.save(fig)


if __name__ == "__main__":
    main()
