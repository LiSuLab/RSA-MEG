# figS1_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/code/figS1.py (md5 7193bf2c8dcf30e8bdcea4aa53bb2f4a); substitutions in figures/v4/code_m14/COPIES.json.
"""Supplementary Fig S1 -- exploratory model RDMs (FIGURE_PLAN_FINAL: S1, pattern M; house-style regeneration of
local_integrity/figs/FigS1_*). The models shown are those labelled 'exploratory' in the v3 freeze
(real/models/MODELS_FROZEN.json labels), drawn from the frozen model file that the freeze points to. Words are
ordered as in Fig 1c (manner class, then condition index). Every plotted value is read at run time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import figlib as FL  # noqa: E402
import schematics  # noqa: E402

STEM = "FigS1"
LAYOUT = {
    "W": 180.0, "H": 47.0, "left": 14.0, "top": 12.0, "size": 25.0, "gap": 2.6, "hdr": 6.2, "grp_lw": 0.5,
    "cb_gap": 2.0, "cb_h": 1.6, "min_grp_label": 4,
}
FROZEN = FL.V / "real" / "models" / "MODELS_FROZEN.json"
# short descriptions (full definitions from MODELS_FROZEN.json go to the caption facts)
SUB = {"V2_M1": "loudness\n(mean and change)", "V2_M2": "initial spectral centroid\nand F0",
       "V2_M3": "manner prototypes\nand acoustic residual", "V2_legacy32": "legacy band spectra",
       "EXP_place": "place of articulation,\nfirst phone", "EXP_voicing": "voicing,\nfirst phone"}


def title(k):
    """Display names spelled out so they do not collide with the simulation method names (M1, M2)."""
    if k.startswith("V2_M"):
        return {"1": "loudness model", "2": "centroid model", "3": "manner-prototype model"}[k[len('V2_M'):]]
    if k.startswith("V2_legacy"):
        return "legacy model"
    if k.startswith("EXP_"):
        return k[len("EXP_"):]
    return k.replace("_", " ")


def main():
    F = FL.Fig(STEM, __file__, {"S1": "M"})
    L = LAYOUT
    fr = F.json(FROZEN)
    npz_path = Path(fr["models_npz"])
    assert FL.md5(npz_path) == fr["models_npz_md5"]
    z = F.npz(npz_path)
    names = [str(n) for n in z["model_names"]]
    show = [k for k in names if fr["labels"].get(k, "").startswith("exploratory")]
    tok = F.json(schematics.TOKENS)
    assert [t["condition_index"] for t in tok] == list(range(1, len(tok) + 1))
    assert [t["word"] for t in tok] == [str(w) for w in z["words"]]
    manner = [t["manner"] for t in tok]
    cats = sorted(set(manner))
    order = np.array(sorted(range(len(tok)), key=lambda i: (cats.index(manner[i]), tok[i]["condition_index"])))
    bounds = np.cumsum([manner.count(c) for c in cats])[:-1]
    fig = FL.figure(L["W"], L["H"])
    out = {}
    for j, k in enumerate(show):
        vec = np.asarray(z[f"rdm_{k}"], float)
        r = rankdata(vec) / len(vec)
        M = squareform(r)[np.ix_(order, order)]
        np.fill_diagonal(M, np.nan)
        x = L["left"] + j * (L["size"] + L["gap"])
        ax = FL.axes_mm(fig, x, L["top"], L["size"], L["size"])
        ax.imshow(M, cmap=FL.CMAP_SEQ, vmin=0, vmax=1, interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=L["grp_lw"])  # lint: layout (cell-edge offset of an image grid)
            ax.axvline(b - 0.5, color="white", lw=L["grp_lw"])  # lint: layout (cell-edge offset of an image grid)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        FL.ftext(fig, x + L["size"] / 2, L["top"] - L["hdr"], title(k), ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
        FL.ftext(fig, x + L["size"] / 2, L["top"] - 0.4, SUB.get(k, ""), ha="center", va="bottom",  # lint: layout
                 fontsize=FL.STYLE["fs_tick"])
        if j == 0:
            starts = np.r_[0, bounds]
            ends = np.r_[bounds, len(order)]
            for c, s0, s1 in zip(cats, starts, ends):
                if s1 - s0 >= L["min_grp_label"]:
                    ax.text(-1, (s0 + s1 - 1) / 2, c, ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
        out[k] = {"key": f"rdm_{k}", "title_shown": title(k), "label": fr["labels"][k], "definition": fr["definitions"].get(k),
                  "n_distinct_values": int(len(np.unique(vec)))}
    cax = FL.axes_mm(fig, L["left"] + (len(show) - 2) * (L["size"] + L["gap"]), L["top"] + L["size"] + L["cb_gap"],
                     2 * L["size"] + L["gap"], L["cb_h"])
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_SEQ, 0, 1), "dissimilarity rank / number of pairs", ticks=[0, 1],
            orientation="horizontal")
    counts = {c: manner.count(c) for c in cats}
    F.panel("S1", plotted="Exploratory model RDMs over the target words (the models labelled 'exploratory "
                          "(supplementary only)' in the frozen model plan), each shown as the rank of each word pair's "
                          "dissimilarity divided by the number of pairs (diagonal blank).",
            ordering="as Fig 1c: words grouped by manner class (token_table.json 'manner'; classes in alphabetical "
                     "order, words by condition index within a class); white lines = class boundaries; classes with "
                     f"fewer than {L['min_grp_label']} words are not labelled",
            manner_counts=counts, models=out, source=f"{FL.rel(npz_path)} (MODELS_FROZEN.json models_npz, md5 checked)",
            note="The sibilant-onset RDM (COV_sibilant) is a covariate in the frozen model plan, not an exploratory "
                 "model, so it is not drawn. Place and voicing are exploratory models added to the four earlier "
                 "models.")
    F.save(fig)


if __name__ == "__main__":
    main()
