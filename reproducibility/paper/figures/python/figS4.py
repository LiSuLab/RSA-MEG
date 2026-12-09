"""figS4.py -- EXEC-FIGD v4 Supplementary Fig S4 (180 x 116 mm), one C panel. FIG_SPEC_V4 r1 §4 FigS4 + S1 alignment
(MJ3, m12; S1-A1). Derived from v3 figures/code/figS4.py (md5 of the v3 file in the provenance; not edited).
2 x 2 grid on one shared 0-1 y scale (share of realisations):
  top left   dSPM four-way outcome, MEG, per method and code (of 150 each; preset criterion)
  top right  dSPM four-way outcome, EEG, per method and code (of 150 each; preset criterion)
  bottom left  two-source arm: MEG sub-facet (both / strong only / weak only / neither, of 25) and EEG sub-facet
               "EEG two-source arm, strong source" (detected / missed, of 25); no null count enters any share
  bottom right misspecified model RDM, MEG and EEG: true vs misspecified per method (of 25; preset criterion)
Counts equal the v3 FigS4 caption-facts counts (asserted against v3 out/FigS4.caption_facts.json)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "FigS4"
W, H = 180.0, 116.0
METHODS = ["U1", "U2", "U3", "M1", "M2", "M2d", "M2e"]       # v3 METHOD_ORDER
CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]
CODES_ABBR = {"uniform": "uni", "heterogeneous": "het", "mixed": "mix", "pure_pattern": "pat"}
FOUR = ("n_only_true", "n_true_plus_false", "n_only_false", "n_none")
TWO = ("n_both", "n_strong_only", "n_weak_only", "n_neither")
CAT_LABEL = {"n_only_true": "clean (preset)",                         # v4 Fig 2b preset words
             "n_true_plus_false": "detected, with cluster peaks outside the point-spread region",
             "n_only_false": "cluster peaks outside the point-spread region only", "n_none": "no cluster"}
TWO_LABEL = {"n_both": "both sources", "n_strong_only": "strong source only", "n_weak_only": "weak source only",
             "n_neither": "neither"}
L = {"left": 12.0, "top": 15.0, "h_top": 27.0, "fw": 80.0, "fx2": 99.5, "bot": 71.0, "h_bot": 25.0, "sub_w": 37.0,
     "sub_gap": 6.0, "bar_w": 0.8, "tint": 0.38, "pair_gap": 0.5, "mx": 102.5, "msub_w": 35.5, "msub_gap": 5.0}
CS_P = {m: FL.SIM / f"cell_summary_{m}.json" for m in ("meg", "eeg")}
V3_FACTS = FL.OUT.parent.parent / "out" / "FigS4.caption_facts.json"      # v3 figures/out (read only)
V3_CODE = FL.FIGDIR / "code" / "figS4.py"
PS4 = FL.PANELS / "FigS4"


def tint(c, a):
    return FL.tint(c, a)


def cs_key(mod, cell, field):
    return FL.num_key(f"results_remote/sim/cell_summary_{mod}.json", ["cells", cell, field])


def four_bar(ax, x, agg, col, bw):
    n = agg["n_realisations"]
    b0 = 0.0
    segs = []
    for k, style in (("n_only_true", {"color": col}),
                     ("n_true_plus_false", {"color": col, "hatch": "//////", "edgecolor": "white"}),
                     ("n_only_false", {"color": tint(col, L["tint"])})):
        v = agg[k] / n
        ax.bar(x, v, bottom=b0, width=bw, lw=0, **style)
        segs.append((k, v))
        b0 += v
    ax.bar(x, 1.0, width=bw, fill=False, edgecolor=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])
    return segs


def axes_common(ax, ylabel=None):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    ax.tick_params(axis="x", length=0, pad=1.0)
    FL.clean(ax, left=ylabel is not None)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=1.5)
    else:
        ax.tick_params(labelleft=False)


def main():
    F = FL.Fig4(STEM, __file__, {"S4": "C"})
    F.add(V3_CODE)
    sc = F.json(FL.SIM_CONFIG)
    rtag = f"{sc['methods']['searchlight_radius_mm']:g}"
    CS = {m: F.json(CS_P[m])["cells"] for m in ("meg", "eeg")}
    dn = F.json(FL.SIMQC / "G2_DIGEST_NUMBERS.json")
    v3 = F.json(V3_FACTS)["panels"]["S4"]["counts"]
    fig = FL.figure(W, H)
    vfile = PS4 / "figS4.values.json"
    out = {"dSPM": {}, "two_source": {}, "misspec": {}}
    shares = {}
    grey = FL.STYLE["ink2"]
    # ---------------- key: four-way categories (top facets and misspecified facets) ----------------
    hk = {"n_only_true": Patch(fc=grey, lw=0), "n_true_plus_false": Patch(fc=grey, hatch="//////", ec="white", lw=0),
          "n_only_false": Patch(fc=tint(grey, L["tint"]), lw=0),
          "n_none": Patch(fc="white", ec=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])}
    rows = [["n_only_true", "n_none"], ["n_true_plus_false"], ["n_only_false"]]
    for r, items in enumerate(rows):
        for c, k in enumerate(items):
            fig.legend(handles=[hk[k]], labels=[CAT_LABEL[k]], loc="upper left", fontsize=FL.STYLE["fs_tick"],
                       handlelength=1.4, handleheight=0.8, handletextpad=0.4, borderaxespad=0, borderpad=0,
                       frameon=False, bbox_to_anchor=((L["left"] + c * 30.0) / W, 1 - (0.6 + r * 2.7) / H))
    FL.ftext(fig, L["fx2"], 0.6, "four-way outcome, preset criterion: dSPM and misspecified-model facets", ha="left", va="top", fontsize=FL.STYLE["fs_tick"], color=grey)
    FL.ftext(fig, L["fx2"], 3.3, "colour = method", ha="left", va="top", fontsize=FL.STYLE["fs_tick"], color=grey)
    # ---------------- top: dSPM four-way, MEG and EEG ----------------
    kern = "dSPM"
    for fi, mod in enumerate(("meg", "eeg")):
        patches = list(dn[f"{mod}_E2_by_patch"].keys())
        codes = [c for c in dn[f"{mod}_E2_by_code_method"].keys() if c != "all"]
        assert codes == CODES and len(patches) == 6
        x0 = L["left"] if fi == 0 else L["fx2"]
        ax = FL.axes_mm(fig, x0, L["top"], L["fw"], L["h_top"])
        out["dSPM"][mod] = {}
        for code in codes:
            out["dSPM"][mod][code] = {}
        for g, m in enumerate(METHODS):
            col = FL.COLOURS[m]
            for j, code in enumerate(codes):
                agg = {k: 0 for k in ("n_realisations",) + FOUR}
                for p in patches:
                    cell = f"{mod}_{code}_{p}_E2|{kern}|{m}|{rtag}|maxstat"
                    c = CS[mod][cell]
                    for k in agg:
                        agg[k] += c[k]
                        F.key("S4", f"cell count {k}", c[k], cs_key(mod, cell, k))
                assert sum(agg[k] for k in FOUR) == agg["n_realisations"] == 150
                assert agg == v3["dSPM"][mod][code][m], (mod, code, m)
                out["dSPM"][mod][code][m] = agg
                segs = four_bar(ax, g * 5 + j, agg, col, L["bar_w"])
                for k, v in segs:
                    fld = f"dSPM/{mod}/{code}/{m}/{k}"
                    shares[fld] = v
                    F.nk("S4", "bar segment (share)", v, vfile, f"shares/{fld}",
                         derivation=f"sum over the 6 patch cells {mod}_{code}_<patch>_E2|dSPM|{m}|{rtag}|maxstat of {k}"
                                    " / 150")
        ax.set_xlim(-0.7, len(METHODS) * 5 - 1.3)
        xs = [g * 5 + j for g in range(len(METHODS)) for j in range(4)]
        ax.set_xticks(xs, labels=[CODES_ABBR[c] for _ in METHODS for c in CODES], rotation=90,
                      fontsize=FL.STYLE["fs_tick"])
        axes_common(ax, "share of realisations (preset)" if fi == 0 else None)
        for g, m in enumerate(METHODS):
            FL.ftext(fig, x0 + (g * 5 + 1.5 + 0.7) / (len(METHODS) * 5 - 0.6) * L["fw"], L["top"] + L["h_top"] + 6.4,
                     m, ha="center", va="top", fontsize=FL.STYLE["fs_label"], fontweight="bold")
        FL.ftext(fig, x0 + L["fw"] / 2, L["top"] + L["h_top"] + 9.6, "method and code, of 150 each", ha="center",
                 va="top", fontsize=FL.STYLE["fs_label"])
        ax.set_title(f"dSPM, {mod.upper()}", fontsize=FL.STYLE["fs_label"], pad=2.0)
    # ---------------- bottom left: two-source arm ----------------
    ts = sc["arms"]["two_source"]
    assert ts["modalities"] == ["meg", "eeg"]
    two_sty = {"n_both": lambda c: {"color": c}, "n_strong_only": lambda c: {"color": tint(c, L["tint"])},
               "n_weak_only": lambda c: {"color": c, "hatch": "xxxx", "edgecolor": "white"}}
    eeg_sty = {"detected": lambda c: {"color": c, "hatch": "....", "edgecolor": "white"},
               "missed": lambda c: {"color": "white", "hatch": "....", "edgecolor": FL.STYLE["hair"]}}
    for j, mod in enumerate(ts["modalities"]):
        x0 = L["left"] + j * (L["sub_w"] + L["sub_gap"])
        ax = FL.axes_mm(fig, x0, L["bot"], L["sub_w"], L["h_bot"])
        out["two_source"][mod] = {}
        for i, m in enumerate(METHODS):
            cell = f"{mod}_twosource|{ts['inverse']}|{m}|{rtag}|maxstat"
            c = CS[mod][cell]
            n = c["n_realisations"]
            assert n == 25
            col = FL.COLOURS[m]
            F.key("S4", "of 25", n, cs_key(mod, cell, "n_realisations"))
            ref = v3["two_source"][mod][m]
            assert all(ref[k] == c[k] for k in TWO + ("n_realisations",)), (mod, m)
            if mod == "meg":
                assert c["weak_detection_evaluable"] and all(c[k] is not None for k in TWO)
                assert sum(c[k] for k in TWO) == n
                b0 = 0.0
                for k in TWO[:3]:
                    v = c[k] / n
                    ax.bar(i, v, bottom=b0, width=L["bar_w"], lw=0, **two_sty[k](col))
                    b0 += v
                    shares[f"two_source/meg/{m}/{k}"] = v
                    F.key("S4", f"count {k}", c[k], cs_key(mod, cell, k))
                    F.nk("S4", "bar segment (share)", v, vfile, f"shares/two_source/meg/{m}/{k}",
                         derivation=f"{cell} {k} / n_realisations")
                F.key("S4", "count n_neither", c["n_neither"], cs_key(mod, cell, "n_neither"))
                out["two_source"][mod][m] = {k: c[k] for k in TWO + ("n_realisations",)}
            else:
                # EEG: the strong source, detected / missed; null counts never enter a share
                assert not c["weak_detection_evaluable"]
                assert c["n_both"] is None and c["n_weak_only"] is None
                det, mis = c["n_strong_detected_exclusive"], c["n_neither"]
                assert det == c["n_strong_only"] and det + mis == n == 25
                v = det / n
                ax.bar(i, v, width=L["bar_w"], lw=0, **eeg_sty["detected"](col))
                ax.bar(i, 1 - v, bottom=v, width=L["bar_w"], lw=0, **eeg_sty["missed"](col))
                shares[f"two_source/eeg/{m}/detected"] = v
                F.key("S4", "count detected", det, cs_key(mod, cell, "n_strong_detected_exclusive"))
                F.key("S4", "count missed", mis, cs_key(mod, cell, "n_neither"))
                F.nk("S4", "bar segment (share)", v, vfile, f"shares/two_source/eeg/{m}/detected",
                     derivation=f"{cell} n_strong_detected_exclusive / n_realisations")
                out["two_source"][mod][m] = {"detected": det, "missed": mis, "n_realisations": n,
                                             "n_both": None, "n_weak_only": None}
            ax.bar(i, 1.0, width=L["bar_w"], fill=False, edgecolor=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.set_xticks(range(len(METHODS)), labels=METHODS, rotation=90)
        axes_common(ax, "share of realisations (preset)" if j == 0 else None)
        ax.set_xlabel("method, of 25 each", labelpad=1.0)
        ax.set_title("MEG two-source arm" if mod == "meg" else "EEG two-source arm, strong source",
                     fontsize=FL.STYLE["fs_label"], pad=2.0)
    # two-source key (MEG categories, EEG categories, criterion)
    hm = [Patch(fc=grey, lw=0), Patch(fc=tint(grey, L["tint"]), lw=0), Patch(fc=grey, hatch="xxxx", ec="white", lw=0),
          Patch(fc="white", ec=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])]
    fig.legend(handles=hm, labels=[TWO_LABEL[k] for k in TWO], loc="upper left", ncol=4, frameon=False,
               fontsize=FL.STYLE["fs_tick"], handlelength=1.4, handleheight=0.8, handletextpad=0.4, columnspacing=1.0,
               borderaxespad=0, borderpad=0, bbox_to_anchor=(L["left"] / W, 1 - 57.0 / H))
    he = [Patch(fc=grey, hatch="....", ec="white", lw=0), Patch(fc="white", hatch="....", ec=FL.STYLE["hair"], lw=0)]
    fig.legend(handles=he, labels=["EEG: strong source detected", "EEG: strong source missed"], loc="upper left",
               ncol=2, frameon=False, fontsize=FL.STYLE["fs_tick"], handlelength=1.4, handleheight=0.8,
               handletextpad=0.4, columnspacing=1.0, borderaxespad=0, borderpad=0,
               bbox_to_anchor=(L["left"] / W, 1 - 59.8 / H))
    FL.ftext(fig, L["left"], 62.8, "detected = a cluster peak in the source's exclusive point-spread region",
             ha="left", va="top", fontsize=FL.STYLE["fs_tick"], color=grey)
    # ---------------- bottom right: misspecified model RDM ----------------
    ms = sc["arms"]["misspec"]
    site = f"{ms['site']}_{ms['radius_mm']:g}"
    for j, mod in enumerate(ms["modalities"]):
        cells = CS[mod]
        base = f"{mod}_{ms['code']}_{site}_{ms['level']}"
        mis_methods = [m for m in METHODS if f"{base}|{ms['inverse']}|{m}mis|{rtag}|maxstat" in cells]
        x0 = L["mx"] + j * (L["msub_w"] + L["msub_gap"])
        ax = FL.axes_mm(fig, x0, L["bot"], L["msub_w"], L["h_bot"])
        out["misspec"][mod] = {}
        ticks, labels = [], []
        for i, m in enumerate(mis_methods):
            for k, suffix in enumerate(("", "mis")):
                cell = f"{base}|{ms['inverse']}|{m}{suffix}|{rtag}|maxstat"
                c = cells[cell]
                agg = {kk: c[kk] for kk in ("n_realisations",) + FOUR}
                assert sum(agg[kk] for kk in FOUR) == agg["n_realisations"] == 25
                assert agg == v3["misspec"][mod][f"{m}{suffix}"], (mod, m, suffix)
                for kk in agg:
                    F.key("S4", f"cell count {kk}", agg[kk], cs_key(mod, cell, kk))
                x = i * 2 + k + i * L["pair_gap"]
                segs = four_bar(ax, x, agg, FL.COLOURS[m], L["bar_w"])
                for kk, v in segs:
                    fld = f"misspec/{mod}/{m}{suffix}/{kk}"
                    shares[fld] = v
                    F.nk("S4", "bar segment (share)", v, vfile, f"shares/{fld}", derivation=f"{cell} {kk} / n_realisations")
                ticks.append(x)
                labels.append(f"{m}" if not suffix else f"{m} mis.")
                out["misspec"][mod][f"{m}{suffix}"] = agg
        ax.set_xlim(-0.6, ticks[-1] + 0.6)
        ax.set_xticks(ticks, labels=labels, rotation=90)
        axes_common(ax, "share of realisations (preset)" if j == 0 else None)
        ax.set_xlabel("method, of 25 each", labelpad=1.0)
        ax.set_title(f"misspecified model RDM, {mod.upper()}", fontsize=FL.STYLE["fs_label"], pad=2.0)
    # FWER (caption keys): dSPM U1 kept its first-round thresholds
    thr = F.json(FL.SIM / "thresholds_meg.json")
    fv = thr["fwer_validation"]["dSPM|U1|20"]
    vals = {"fwer": fv["fwer"], "n_exceed": fv["n_exceed"], "ci_lo": fv["ci95_clopper_pearson"][0],
            "ci_hi": fv["ci95_clopper_pearson"][1], "round": fv["round"], "gated": fv["gated"], "n": thr["n_validation"]}
    blk, nf = FL.block_text(thr, fv["round"])
    assert nf == vals["n"]
    vals["block"] = blk
    for f, v in vals.items():
        F.key("S4", "legend (caption)", v, f"q1v4.fwer.meg.dSPM.U1.20.{f}")
    FL.save_values(vfile, {"figure": "FigS4", "shares": shares, "counts": out,
                           "rule": "share = count / n_realisations; EEG two-source: detected = "
                                   "n_strong_detected_exclusive (== n_strong_only), missed = n_neither; null counts "
                                   "(EEG n_both, n_weak_only) never enter a share"})
    F.panel("S4", family="C", plotted="Share of realisations per outcome category. Top: dSPM kernel, all six "
            "patches at the middle amplitude (E2), four-way outcome under the preset criterion per method and code "
            "(150 realisations per bar), MEG and EEG. Bottom left: two-source arm (strong HG-15 uniform source, weak "
            "STG-15 pure-pattern source), MEG with both / strong only / weak only / neither and EEG with the strong "
            "source detected / missed (25 realisations per bar). Bottom right: four-way outcome (preset) with the "
            "true and the misspecified model RDM, HG-15 mixed code, E2 (25 per bar). Colour = method; fill style = "
            "category.", counts=out, categories=CAT_LABEL, two_source_categories=TWO_LABEL,
            settings={"dSPM": f"maxstat inference, {rtag}-mm searchlight", "two_source": ts, "misspec": ms},
            fwer_dspm_u1=vals, values_file=FL.rel(vfile), v3_counts_equal=True,
            two_source_rule=sc["outcomes"]["two_source_exclusive_truth"]["rule"])
    F.save(fig)


if __name__ == "__main__":
    main()
