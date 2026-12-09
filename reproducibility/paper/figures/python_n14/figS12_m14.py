# figS12_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/figS12.py (md5 9ee216ccbc7efb2cb9a0401a7f7b6af9); substitutions in figures/v4/code_m14/COPIES.json.
"""figS12.py -- EXEC-FIGD v4 Supplementary Fig S12 (180 x 55 mm), one I panel. FIG_SPEC_V4 r1 §4 FigS12 (synthesis §9a.4;
K16). New layout of v3 Fig 6b content (v3 figures/code/fig6.py panel_b; md5 in the provenance; not edited): one facet per
searchlight method (M1 | M2d | M2e | M2), rows = the four a priori leakage hypotheses, correlation r between each
hypothesis's predicted searchlight map and the observed group A1 map with its 95 % bootstrap CI; every marker open in
the method colour; no ranking marks (no filled best marker, no p_best numbers; p_best stays in Table X).
Data: real/q2mod/results/e17/group_e17.json c8 (Experiment E); v3 M2 = c8.v3_reference_M2, asserted equal to the v3
group_c8_wb.json A1 entries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "FigS12"
W, H = 180.0, 55.0
HYP_NAME = {"H_early": "early auditory", "H_assoc": "association", "H_lang": "language", "H_distr": "distributed"}
HYPS = ["H_early", "H_assoc", "H_lang", "H_distr"]
METHODS = [("M1", "M1"), ("M2d", "M2d"), ("M2e", "M2e"), ("v3_reference_M2", "M2")]
TITLE = {"v3_reference_M2": "M2 (pre-specified map)"}  # lead ruling 2026-12-09: the M2 facet says it is the v3 reference map
L = {"left": 24.0, "top": 7.0, "w": 36.0, "gap": 3.5, "h": 33.0, "ms": 3.2, "mew": 0.8, "elw": 0.8,
     "xlim": (-0.6, 0.8), "xticks": [-0.5, 0, 0.5]}
E17 = FL.V / "real" / "q2mod" / "results" / "e17" / "group_e17.json"
C8WB = FL.V / "real" / "results" / "group" / "group_c8_wb.json"
V3_FIG6 = FL.FIGDIR / "code" / "fig6.py"
PS12 = FL.PANELS / "FigS12"


def main():
    F = FL.Fig4(STEM, __file__, {"S12": "I"})
    F.add(V3_FIG6)
    g = F.json(E17)
    c8 = g["c8"]
    wb = F.json(C8WB)["A1"]
    assert [m for m, _ in METHODS] == list(c8.keys())
    for h in HYPS:   # v3 reference equals the v3 file (FIG_SPEC FigS12 data check)
        assert c8["v3_reference_M2"][h]["r"] == wb[h]["r"] and c8["v3_reference_M2"][h]["ci95"] == wb[h]["ci95"], h
    n = len(g["subjects"])
    F.key("S12", "N = 9 (caption)", n, "expE.design.n_listeners")
    assert n == 9 and sorted(g["subjects"]) == sorted(wb["subjects"])
    lo_all, hi_all = [], []
    fig = FL.figure(W, H)
    out = {}
    for j, (m, lab) in enumerate(METHODS):
        d = c8[m]
        assert set(k for k in d if k.startswith("H_")) == set(HYPS)
        col = FL.COLOURS["M2" if m == "v3_reference_M2" else m]
        x0 = L["left"] + j * (L["w"] + L["gap"])
        ax = FL.axes_mm(fig, x0, L["top"], L["w"], L["h"])
        out[lab] = {}
        for i, h in enumerate(HYPS):
            e = d[h]
            r, lo, hi = e["r"], e["ci95"][0], e["ci95"][1]
            F.key("S12", "r (marker)", r, f"expE.c8.{m}.{h}.r")
            F.key("S12", "CI low (bar end)", lo, f"expE.c8.{m}.{h}.ci_lo")
            F.key("S12", "CI high (bar end)", hi, f"expE.c8.{m}.{h}.ci_hi")
            F.key("S12", "bootstrap resamples (caption)", e["n_boot"], f"expE.c8.{m}.{h}.n_boot")
            assert lo <= r <= hi
            lo_all.append(lo)
            hi_all.append(hi)
            ax.plot([lo, hi], [i, i], color=col, lw=L["elw"], solid_capstyle="butt", zorder=2)
            ax.plot([r], [i], ls="", marker="o", ms=L["ms"], mfc="white", mec=col, mew=L["mew"], zorder=3)
            out[lab][h] = {"r": r, "ci95": [lo, hi], "n_boot": e["n_boot"]}
        ax.axvline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
        ax.set_ylim(len(HYPS) - 0.5, -0.5)
        ax.set_yticks(range(len(HYPS)))
        ax.set_yticklabels([HYP_NAME[h] for h in HYPS] if j == 0 else [])
        ax.set_xlim(*L["xlim"])
        ax.set_xticks(L["xticks"], labels=[FL.minus(f"{t:g}") for t in L["xticks"]])
        FL.clean(ax)
        if j > 0:
            ax.tick_params(axis="y", length=0)
        ax.set_title(TITLE.get(m, lab), fontsize=FL.STYLE["fs_label"], color=FL.STYLE["ink"], pad=2.0)
    assert min(lo_all) > L["xlim"][0] and max(hi_all) < L["xlim"][1]
    FL.ftext(fig, L["left"] + (4 * L["w"] + 3 * L["gap"]) / 2, L["top"] + L["h"] + 6.2,
             "r, predicted vs observed group A1 map", ha="center", va="top", fontsize=FL.STYLE["fs_label"])
    meta = {m: {"observed_window_ms": c8[m].get("observed_window_ms", wb["observed_window_ms"]),
                "n_realisations": c8[m].get("n_realisations")} for m, _ in METHODS}
    vfile = PS12 / "figS12.values.json"
    win = wb["observed_window_ms"]
    assert all(v["observed_window_ms"] == win for v in meta.values())
    F.nk("S12", "observed window start (caption)", win[0], vfile, "observed_window_ms/0",
         derivation="group_e17.json c8.<M>.observed_window_ms[0] (all four equal; v3 group_c8_wb A1 the same)")
    F.nk("S12", "observed window end (caption)", win[1], vfile, "observed_window_ms/1",
         derivation="group_e17.json c8.<M>.observed_window_ms[1]")
    FL.save_values(vfile, {"figure": "FigS12", "observed_window_ms": win, "per_method": meta, "fits": out,
                           "xlim_design": list(L["xlim"])})
    F.panel("S12", family="I", plotted="Leakage-prediction fits (C8) for A1, one facet per searchlight method (M1, M2d, "
            "M2e and the v3 M2 map): correlation r (95 % bootstrap CI) between each a priori hypothesis's predicted "
            "searchlight map (simulated through the frozen generator) and the observed group A1 map, MEG source cohort. "
            "Rows use the hypothesis names (early auditory, association, language, distributed). Open markers in the "
            "method colour; no ranking marks (p_best stays in Table X).", facet_titles={lab: TITLE.get(m, lab) for m, lab in METHODS}, fits=out, hypothesis_names=HYP_NAME,
            subjects=g["subjects"], values_file=FL.rel(vfile), v3_reference_equals_group_c8_wb=True,
            x_axis_design=list(L["xlim"]))
    F.save(fig)


if __name__ == "__main__":
    main()
