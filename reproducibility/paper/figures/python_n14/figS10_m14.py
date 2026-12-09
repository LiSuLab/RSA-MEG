# figS10_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/figS10.py (md5 cc0eb440809c39036f6e2a4429838939); substitutions in figures/v4/code_m14/COPIES.json.
"""figS10.py -- EXEC-FIGD v4 Supplementary Fig S10 (180 x 72 mm), one M panel. FIG_SPEC_V4 r1 §4 FigS10.
Each listener's gradiometer crossnobis RDM (olc) averaged over the H1 windows, shown as the Fig 1c rank transform
(rank of each pair's dissimilarity / number of pairs), words grouped by manner class as in Fig 1c; 2 rows x 6 matrices of
26 mm sorted by listener ID; dual-system listeners marked with a diamond as in Fig 4b; one colour bar.
Matrices: $F/panels/FigS10/figS10_listener_H1_rdms.npz (prep_fig1.py; NEEDS_KEY values npz)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "FigS10"
W, H = 180.0, 72.0
L = {"left": 13.5, "size": 26.0, "gap": 1.5, "top": [4.6, 36.2], "title_dy": 0.8, "cb_y": 64.6, "cb_h": 1.4,
     "cb_w": 54.0, "grp_lw": 0.5, "min_grp_label": 4}
NPZ = FL.PANELS / "FigS10" / "figS10_listener_H1_rdms.npz"
GS_P = FL.GROUP / "group_sensor.json"
TOKENS = FL.V / "real" / "models" / "token_table.json"


def rank_square(vec, order):
    r = rankdata(np.asarray(vec, float)) / len(vec)
    M = squareform(r)[np.ix_(order, order)]
    np.fill_diagonal(M, np.nan)
    return M


def num_id(s):
    return int(s.lstrip("E"))


def main():
    global H
    F = FL.Fig4(STEM, __file__, {"S10": "M"})
    z = F.npz(NPZ)
    gs = F.json(GS_P)
    tok = F.json(TOKENS)
    rdms = np.asarray(z["listener_H1_rdm_grad_crossnobis"], float)
    subs = [str(s) for s in z["subjects"]]
    assert rdms.shape == (len(subs), 2016) and len(subs) == gs["n_meg"]
    assert list(np.asarray(z["h1_windows"]).tolist()) == gs["H1_windows"]
    assert sorted(subs) == sorted(gs["meg_subjects"])
    show = sorted(subs, key=num_id)
    # m14: two rows of as many columns as needed; the matrix size shrinks to fit the 180-mm width, vertical gaps
    # and the colour-bar offset keep their v4 values (12 listeners: unchanged layout)
    ncol = -(-len(show) // 2)
    v_gap, cb_gap, bottom = L["top"][1] - L["top"][0] - L["size"], L["cb_y"] - L["top"][1] - L["size"], H - L["cb_y"]
    size0 = L["size"]  # the v4 matrix size (6 columns), for the key offset below
    L["size"] = min(L["size"], (W - L["left"] - (ncol - 1) * L["gap"] - 1.0) / ncol)  # lint: layout
    L["top"] = [L["top"][0], L["top"][0] + L["size"] + v_gap]
    L["cb_y"] = L["top"][1] + L["size"] + cb_gap
    H = L["cb_y"] + bottom
    dual = set(gs["meg_subjects"]) & set(gs["eeg_subjects"])
    manner = [t["manner"] for t in tok]
    cats = sorted(set(manner))
    order = np.array(sorted(range(len(tok)), key=lambda i: (cats.index(manner[i]), tok[i]["condition_index"])))
    bounds = np.cumsum([manner.count(c) for c in cats])[:-1]
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(order)]
    fig = FL.figure(W, H)
    for k, s in enumerate(show):
        r, j = divmod(k, ncol)
        x, y = L["left"] + j * (L["size"] + L["gap"]), L["top"][r]
        ax = FL.axes_mm(fig, x, y, L["size"], L["size"])
        ax.imshow(rank_square(rdms[subs.index(s)], order), cmap=FL.CMAP_SEQ, vmin=0, vmax=1, interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=L["grp_lw"])
            ax.axvline(b - 0.5, color="white", lw=L["grp_lw"])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        FL.ftext(fig, x + L["size"] / 2, y - L["title_dy"], s, ha="center", va="bottom", fontsize=FL.STYLE["fs_label"])
        if s in dual:
            fig.add_artist(Line2D([(x + L["size"] / 2 - 4.2) / W], [1 - (y - L["title_dy"] - 1.15) / H], ls="",
                                  marker="D", ms=2.2, mfc=FL.STYLE["ink"], mec=FL.STYLE["ink"], mew=0.5,
                                  transform=fig.transFigure))
        if j == 0:
            for c, s0, s1 in zip(cats, starts, ends):
                if s1 - s0 >= L["min_grp_label"]:
                    ax.text(-1, (s0 + s1 - 1) / 2, c, ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
        F.nk("S10", f"{s} H1 RDM (drawn, 2016 values)", {"n_pairs": int(rdms.shape[1]),
             "min": float(rdms[subs.index(s)].min()), "max": float(rdms[subs.index(s)].max())}, NPZ,
             f"listener_H1_rdm_grad_crossnobis/{subs.index(s)}",
             derivation="mean of <S>_sensor.npz olc__grad__rdm_crossnobis over the H1 windows (prep_fig1.py)")
    cx = L["left"] + (ncol * L["size"] + (ncol - 1) * L["gap"] - L["cb_w"]) / 2  # m14: centred on the grid
    cax = FL.axes_mm(fig, cx, L["cb_y"], L["cb_w"], L["cb_h"])
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_SEQ, 0, 1), "dissimilarity rank / number of pairs", ticks=[0, 1],
            orientation="horizontal")
    key_dx = 4 * (size0 + L["gap"]) - (2 * (size0 + L["gap"]) + (2 * size0 + L["gap"] - L["cb_w"]) / 2 + L["cb_w"])
    kx = cx + L["cb_w"] + key_dx  # m14: after the colour bar, at the v4 offset
    fig.add_artist(Line2D([(kx + 0.8) / W], [1 - (L["cb_y"] + 0.9) / H], ls="", marker="D", ms=2.2,
                          mfc=FL.STYLE["ink"], mec=FL.STYLE["ink"], mew=0.5, transform=fig.transFigure))
    FL.ftext(fig, kx + 2.2, L["cb_y"] + 0.9, "MEG and EEG sensor data", ha="left", va="center",
             fontsize=FL.STYLE["fs_tick"])
    h1 = gs["H1_windows"]
    w = gs["windows"]
    F.key("S10", "H1 start (caption)", w[h1[0]][0], FL.num_key(FL.GS_REL, ["windows", h1[0], 0]))
    F.key("S10", "H1 end (caption)", w[h1[-1]][1], FL.num_key(FL.GS_REL, ["windows", h1[-1], 1]))
    F.key("S10", f"N = {gs['n_meg']} (caption)", gs["n_meg"], FL.num_key(FL.GS_REL, ["n_meg"]))
    F.panel("S10", family="M", plotted="Each listener's gradiometer crossnobis RDM (overlap-corrected) averaged over the "
            "H1 windows, shown as the rank of each pair's dissimilarity divided by the number of pairs (diagonal blank), "
            "words grouped by manner class as in Fig 1c (white lines = class boundaries); listeners sorted by ID; "
            "diamonds mark the listeners with MEG and EEG sensor data.", listeners=show, dual_system=sorted(dual, key=num_id),
            values_npz=FL.rel(NPZ), ordering="as Fig 1c (token_table.json manner, classes alphabetical, words by "
            "condition index)", h1_windows=h1)
    F.save(fig)


if __name__ == "__main__":
    main()
