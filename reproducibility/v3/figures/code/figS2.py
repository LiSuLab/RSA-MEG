"""Supplementary Fig S2 -- per-participant searchlight maps (FIGURE_PLAN_FINAL: S2, pattern A).
Each listener's whole-cortex A1 RSA searchlight map (crossnobis, C4 window) from real/results/group/C4_maps.npz
(crossnobis_A1_per_participant), on the inflated fsaverage cortex. Every plotted value is read at run time."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "FigS2"
LAYOUT = {
    "W": 180.0, "H": 78.0, "left": 2.0, "top": 9.0, "bw": 25.0, "bh": 17.0, "b_gap_h": 0.5, "col_gap": 3.5,
    "row_pitch": 22.5, "lab_dy": 0.4, "view_dy": 3.2, "cb_dx": 2.0, "cb_w": 1.6, "cb_h": 30.0,
}
MODEL = "A1"
DIST = "crossnobis"


def main():
    F = FL.Fig(STEM, __file__, {"S2": "A"})
    L = LAYOUT
    FL.fsavg(F)
    c4 = F.npz(FL.GROUP / "C4_maps.npz")
    c4j = F.json(FL.GROUP / "group_c4.json")
    key = [k for k in c4j if k.startswith(f"{DIST}/{MODEL}/window_")][0]
    wl = json.loads(key.split("window_", 1)[1])
    per = np.asarray(c4[f"{DIST}_{MODEL}_per_participant"], float)
    subs = [str(s) for s in c4[f"{DIST}_{MODEL}_subjects"]]
    assert per.shape[0] == len(subs) == c4j[key]["n"]
    assert np.allclose(np.nanmean(per, 0), np.asarray(c4[f"{DIST}_{MODEL}_mean"], float), equal_nan=True)
    vmax = float(np.nanmax(np.abs(per)))
    fig = FL.figure(L["W"], L["H"])
    ncol = int(np.ceil(np.sqrt(len(subs))))
    pair_w = 2 * L["bw"] + L["b_gap_h"]
    for i, s in enumerate(subs):
        r, c = divmod(i, ncol)
        x = L["left"] + c * (pair_w + L["col_gap"])
        y = L["top"] + r * L["row_pitch"]
        for k, h in enumerate(("lh", "rh")):
            ax = FL.axes_mm(fig, x + k * (L["bw"] + L["b_gap_h"]), y, L["bw"], L["bh"])
            FL.brain(ax, h, per[i], FL.CMAP_DIV, -vmax, vmax, view="lateral")
        FL.ftext(fig, x + L["bw"] + L["b_gap_h"] / 2, y + L["bh"] + L["lab_dy"], s, ha="center", va="top",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
    for c in range(ncol):
        for k, lab in enumerate(("left", "right")):
            FL.ftext(fig, L["left"] + c * (pair_w + L["col_gap"]) + k * (L["bw"] + L["b_gap_h"]) + L["bw"] / 2,
                     L["top"] - L["view_dy"], lab, ha="center", va="bottom", fontsize=FL.STYLE["fs_tick"],
                     color=FL.STYLE["ink2"])
    cx = L["left"] + ncol * pair_w + (ncol - 1) * L["col_gap"] + L["cb_dx"]
    cax = FL.axes_mm(fig, cx, L["top"] + L["row_pitch"] - (L["cb_h"] - L["bh"]) / 2, L["cb_w"], L["cb_h"])
    tv = FL.floor_sig(vmax, 2)
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -vmax, vmax), f"{MODEL} partial ρ ({DIST})", ticks=[-tv, 0, tv])
    F.num("S2", f"±{tv:g}", vmax, FL.GROUP / "C4_maps.npz", f"max |{DIST}_{MODEL}_per_participant| (colour limit); "
          "end ticks truncated to 2 significant digits")
    F.panel("S2", plotted=f"Each listener's whole-cortex RSA searchlight map for model {MODEL} ({DIST} distance; "
                          f"partial Spearman rho with the frozen covariates, averaged over the analysis windows fully inside "
                          f"{wl[0]}–{wl[1]} ms; DESIGN_REAL C4 map), morphed to fsaverage ico4; left and right lateral "
                          "views; no threshold.",
            source=f"real/results/group/C4_maps.npz:{DIST}_{MODEL}_per_participant (subjects from "
                   f"{DIST}_{MODEL}_subjects); window from group_c4.json key '{key}'",
            n=len(subs), subjects=subs, colour_scale={"limits": [-vmax, vmax], "rule": "max |value| over all listeners"},
            check="mean over listeners equals C4_maps.npz crossnobis_A1_mean (asserted)",
            rendering=f"{FL.RENDER_RULE}; "
                      f"rasterised at {FL.STYLE['dpi_raster']} dpi "
                      "inside the PDF")
    F.save(fig)


if __name__ == "__main__":
    main()
