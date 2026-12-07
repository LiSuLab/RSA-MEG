"""Supplementary Fig S3 -- PSF-predicted vs observed peak-location error (FIGURE_PLAN_FINAL: S3, pattern Sc).
x: geodesic peak-location error of the noise-free mean point-spread map of each patch (sim/results/
psf_prediction_<mod>.json, MNE); y: observed median geodesic peak-location error of each method over its detected
ipsilateral realisations at that patch (G2_DIGEST_NUMBERS <mod>_E2_by_patch, MNE, E2, all codes). One small scatter per
method (columns) and modality (rows), so that method identity never rests on colour alone. HG-15 and IFG-15 are
marked. Every plotted value is read at run time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "FigS3"
LAYOUT = {
    "W": 180.0, "H": 80.0, "left": 14.0, "top": 7.0, "w": 19.5, "h": 22.0, "gap": 3.6, "vgap": 9.0,
    "near_mm": 1.3, "tick_round_mm": 10.0, "pad_frac": 0.05, "ms_big": 3.6, "ms_small": 2.4, "mew": 0.6,
    "xlab_dy": 6.0, "leg_dy": 10.0, "leg_h": 3.0,
}
PATCH_MARKER = {"HG": "o", "STG": "s", "IFG": "^"}


def main():
    F = FL.Fig(STEM, __file__, {"S3": "Sc"})
    L = LAYOUT
    sc = F.json(FL.V / "sim" / "code" / "sim_config.json")
    r_big = max(sc["patch_radii_mm"])
    MARKED = tuple(f"{s}_{r_big:g}" for s in ("HG", "IFG"))  # plan: HG and IFG at the larger patch radius
    mk = " and ".join(p.replace("_", "-") for p in MARKED)
    mods = ["meg", "eeg"]
    dn = F.json(FL.SIMQC / "G2_DIGEST_NUMBERS.json")
    fig = FL.figure(L["W"], L["H"])
    xmax = ymax = 0.0  # lint: param (running maxima)
    data = {}
    for mod in mods:
        pp = F.json(FL.SIM / f"psf_prediction_{mod}.json")
        bp = dn[f"{mod}_E2_by_patch"]
        data[mod] = {m: [] for m in FL.METHOD_ORDER}
        for patch in bp:
            e = pp["entries"][f"MNE|{patch}"]
            assert not e["peak_contralateral"]
            xmax = max(xmax, e["ple_geo_mm"])
            for m in FL.METHOD_ORDER:
                d = bp[patch][m]
                y = d["ple_geo_median_det_ipsi"]
                ok = y is not None and bool(np.isfinite(y))
                data[mod][m].append({"patch": patch, "x": e["ple_geo_mm"], "y": y if ok else None,
                                     "n_ple_ipsi": d["n_ple_ipsi"], "n_detected": d["n_detected"], "n": d["n"]})
                if ok:
                    ymax = max(ymax, y)
    step = L["tick_round_mm"]
    xlim = float(np.ceil(xmax / step) * step)
    ylim = float(np.ceil(ymax / step) * step)
    sx = L["w"] / (xlim * (1 + 2 * L["pad_frac"]))
    sy = L["h"] / (ylim * (1 + L["pad_frac"]))
    out = {}
    offsets, moved = [], []
    for ri, mod in enumerate(mods):
        y0 = L["top"] + ri * (L["h"] + L["vgap"])
        out[mod] = {}
        for ci, m in enumerate(FL.METHOD_ORDER):
            ax = FL.axes_mm(fig, L["left"] + ci * (L["w"] + L["gap"]), y0, L["w"], L["h"])
            d0 = min(xlim, ylim)
            ax.plot([0, d0], [0, d0], color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
            c = FL.COLOURS[m]
            placed = []
            n_missing = 0
            pts = sorted(data[mod][m], key=lambda q: q["patch"] not in MARKED)  # marked patches are placed first
            for pt in pts:
                if pt["y"] is None:
                    n_missing += 1
                    continue
                px, py = pt["x"] * sx, pt["y"] * sy
                k = sum(1 for qx, qy in placed if np.hypot(qx - px, qy - py) < L["near_mm"])
                off = ((k + 1) // 2) * (1 if k % 2 else -1) * L["near_mm"]
                placed.append((px, py))
                pt["display_offset_mm"] = off
                offsets.append(abs(off))
                if off:
                    moved.append(f"{mod.upper()} {m} {pt['patch'].replace('_', '-')}")
                site, rad = pt["patch"].split("_")
                big = float(rad) == r_big
                marked = pt["patch"] in MARKED
                ax.plot(pt["x"] + off / sx, pt["y"], ls="none", marker=PATCH_MARKER[site],
                        ms=L["ms_big"] if big else L["ms_small"], mfc=c if marked else "white", mec=c, mew=L["mew"],
                        zorder=3 if marked else 2, clip_on=False)
            ax.set_xlim(-L["pad_frac"] * xlim, xlim * (1 + L["pad_frac"]))
            ax.set_ylim(-L["pad_frac"] * ylim, ylim)
            xt = [0, xlim / 2, xlim]
            ax.set_xticks(xt)
            ax.set_xticklabels([f"{v:g}" for v in xt] if ri == len(mods) - 1 else [])
            FL.clean(ax, left=(ci == 0))
            if ci == 0:
                ax.set_ylabel(f"{mod.upper()}\nobserved (mm)")
            if ri == 0:
                ax.set_title(FL.SHORT[m], fontsize=FL.STYLE["fs_label"], fontweight="bold", pad=2.0)  # lint: layout
            out[mod][m] = {"points": data[mod][m], "n_points_without_observed_value": n_missing}
    yb = L["top"] + len(mods) * L["h"] + (len(mods) - 1) * L["vgap"]
    xmid = L["left"] + (len(FL.METHOD_ORDER) * L["w"] + (len(FL.METHOD_ORDER) - 1) * L["gap"]) / 2
    FL.ftext(fig, xmid, yb + L["xlab_dy"], "PSF-predicted peak error (mm)", ha="center", va="top",
             fontsize=FL.STYLE["fs_label"])
    ink = FL.STYLE["ink"]
    radii = sorted({p["patch"].split("_")[1] for p in data[mods[0]][FL.METHOD_ORDER[0]]}, key=float)
    hp = []
    for s, mkr in PATCH_MARKER.items():
        for r in radii:
            p = f"{s}_{r}"
            big = float(r) == r_big
            hp.append(Line2D([], [], ls="none", marker=mkr, ms=L["ms_big"] if big else L["ms_small"],
                             mfc=ink if p in MARKED else "white", mec=ink, mew=L["mew"], label=p.replace("_", "-")))
    axl = FL.axes_mm(fig, L["left"], yb + L["leg_dy"], 2 * xmid - 2 * L["left"], L["leg_h"])
    axl.axis("off")
    axl.legend(handles=hp, loc="center", ncol=len(hp), fontsize=FL.STYLE["fs_tick"], handletextpad=0.3,
               columnspacing=1.4, borderaxespad=0)
    F.panel("S3", plotted="One small scatter per method (columns) and modality (rows); each point is one simulated patch. "
                          "x: geodesic peak-location error of the noise-free mean point-spread map of that patch (MNE); "
                          "y: the method's median geodesic peak-location error over its detected realisations with an "
                          "ipsilateral peak (MNE, level E2, all four codes pooled). Grey line: y = x.",
            encodings={"column (and colour)": "method", "marker shape": "site (HG, STG, IFG)",
                       "marker size": f"patch radius (larger = {r_big:g} mm)",
                       "filled": f"{mk}; open: other patches",
                       "horizontal offset": f"points that would overlap (closer than {L['near_mm']:g} mm on the page) "
                                            "are set side by side in steps of that size, alternating right and left "
                                            f"(maximum offset {max(offsets):g} mm on the page, about "
                                            f"{max(offsets) / sx:.1f} mm on the x axis; {len(moved)} points offset: "
                                            f"{', '.join(moved)}); {mk} are placed first; the offset of each point is "
                                            "listed (display_offset_mm)"},
            radii_mm=radii, per_modality=out, axis_limits_mm={"x": [0, xlim], "y": [0, ylim]},
            sources={"x": "sim/results/psf_prediction_<mod>.json entries['MNE|<patch>'].ple_geo_mm",
                     "y": "sim/qc/ssim_g3/G2_DIGEST_NUMBERS.json <mod>_E2_by_patch.<patch>.<method>."
                          "ple_geo_median_det_ipsi (n = n_ple_ipsi)"},
            note="Points with no detected ipsilateral realisation have no observed value and are not drawn "
                 "(count per facet). Medians are unpaired; paired method differences are in Fig 2c.")
    F.save(fig)


if __name__ == "__main__":
    main()
