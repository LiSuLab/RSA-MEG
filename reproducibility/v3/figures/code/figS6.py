"""Supplementary Fig S6 -- MEG-EEG fusion (FIGURE_PLAN_FINAL: S6, pattern M; exploratory).
Group-mean similarity between each listener's MEG gradiometer RDM at one window and EEG RDM at another window
(window x window), partial (frozen covariates) and plain Spearman, with the sign-flip clusters
(real/results/group/fusion_meg_eeg.npz, group_fusion.json). Every plotted value is read at run time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "FigS6"
LAYOUT = {
    "W": 180.0, "H": 72.0, "left": 16.0, "top": 10.0, "size": 54.0, "gap": 16.0, "cb_dx": 3.0, "cb_w": 1.6,
    "txt_dy": 0.6, "sub_up": 3.6, "out_lw": 0.8,
}
KINDS = (("partial", "partial Spearman (frozen covariates)"), ("plain", "plain Spearman"))


def grid_outline(mask, xc, yc, dx, dy):
    segs = []
    nr, nc = mask.shape
    for i in range(nr):
        for j in range(nc):
            if not mask[i, j]:
                continue
            x0, x1, y0, y1 = xc[j] - dx / 2, xc[j] + dx / 2, yc[i] - dy / 2, yc[i] + dy / 2
            if i == 0 or not mask[i - 1, j]:
                segs.append([(x0, y0), (x1, y0)])
            if i == nr - 1 or not mask[i + 1, j]:
                segs.append([(x0, y1), (x1, y1)])
            if j == 0 or not mask[i, j - 1]:
                segs.append([(x0, y0), (x0, y1)])
            if j == nc - 1 or not mask[i, j + 1]:
                segs.append([(x1, y0), (x1, y1)])
    return segs


def main():
    F = FL.Fig(STEM, __file__, {"S6": "M"})
    L = LAYOUT
    alpha_cl = FL.cluster_alpha(F, "S6")
    z = F.npz(FL.GROUP / "fusion_meg_eeg.npz")
    gj = F.json(FL.GROUP / "group_fusion.json")
    win = np.asarray(z["window_ms"], float)
    cen = win.mean(axis=1)
    step = float(np.median(np.diff(cen)))
    assert [str(s) for s in z["subjects"]] == gj["subjects"]
    means = {k: np.asarray(z[f"{k}__mean"], float) for k, _ in KINDS}
    vmax = float(max(np.nanmax(np.abs(m)) for m in means.values()))
    fig = FL.figure(L["W"], L["H"])
    ext = [cen[0] - step / 2, cen[-1] + step / 2, cen[0] - step / 2, cen[-1] + step / 2]
    out = {}
    for j, (k, lab) in enumerate(KINDS):
        x = L["left"] + j * (L["size"] + L["gap"])
        ax = FL.axes_mm(fig, x, L["top"], L["size"], L["size"])
        ax.imshow(means[k], cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax, origin="lower", extent=ext,
                  interpolation="nearest", aspect="equal")
        ax.plot(ext[:2], ext[2:], color=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], ls=FL.SURF["dash"])
        res = gj[k]
        sig = [c for c in res["clusters"] if c["p_fwer"] < alpha_cl]
        txt = []
        for c in sig:
            m = np.zeros(means[k].shape, bool)
            for i_meg, i_eeg in c["nodes_meg_eeg_window"]:
                m[i_meg, i_eeg] = True
            ax.add_collection(LineCollection(grid_outline(m, cen, cen, step, step), colors=FL.STYLE["ink"],
                                             linewidths=L["out_lw"]))
            p = FL.fmt_p(c["p_fwer"], res["n_signs"])
            txt.append(f"cluster {c['n_nodes']} cells, p = {p}")
            F.num("S6", txt[-1], [c["n_nodes"], c["p_fwer"]], FL.GROUP / "group_fusion.json",
                  f"{k}/clusters[sig]/n_nodes, p_fwer")
        if not sig:
            txt.append("no cluster below the FWER level")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_xlabel("EEG window centre (ms)")
        ax.set_ylabel("MEG gradiometer window centre (ms)" if j == 0 else "")
        FL.ftext(fig, x + L["size"] / 2, L["top"] - L["sub_up"], lab, ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
        FL.ftext(fig, x + L["size"] / 2, L["top"] - L["txt_dy"], "; ".join(txt), ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_tick"])
        out[k] = {"label": lab, "cluster_forming_t": res["threshold_t"], "n": res["n"], "n_signs": res["n_signs"],
                  "significant_clusters": [{"sign": c["sign"], "n_nodes": c["n_nodes"], "p_fwer": c["p_fwer"]} for c in sig],
                  "all_clusters_n": len(res["clusters"])}
    cax = FL.axes_mm(fig, L["left"] + 2 * L["size"] + L["gap"] + L["cb_dx"], L["top"], L["cb_w"], L["size"])
    tv = FL.floor_sig(vmax, 2)
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -vmax, vmax), "group-mean ρ", ticks=[-tv, 0, tv])
    F.num("S6", f"±{tv:g}", vmax, FL.GROUP / "fusion_meg_eeg.npz", "max |partial__mean, plain__mean| (colour limit); "
          "end ticks truncated to 2 significant digits")
    F.panel("S6", plotted="MEG-EEG fusion (exploratory): for each listener with both recordings, the similarity between "
                          "the MEG gradiometer RDM at one analysis window (y) and the EEG RDM at another window (x), "
                          "averaged over listeners. Left: partial Spearman with the frozen covariates (Pearson r of "
                          "covariate-residualised ranks); right: plain Spearman. Dashed line: same window.",
            statistic=gj["statistic"], test=gj["test"], n=gj["n"], subjects=gj["subjects"],
            windows_ms=[win[0].tolist(), win[-1].tolist()], window_step_ms=step,
            outline=f"cluster with two-sided sign-flip cluster-mass FWER p < {alpha_cl:g} (cluster-forming t from "
                    "group_fusion.json threshold_t)",
            clusters=out, colour_scale={"limits": [-vmax, vmax], "rule": "max |group mean| over both matrices"},
            source="real/results/group/fusion_meg_eeg.npz (<kind>__mean, window_ms); group_fusion.json (clusters)")
    F.save(fig)


if __name__ == "__main__":
    main()
