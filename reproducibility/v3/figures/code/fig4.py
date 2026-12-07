"""Fig 4 -- story data, Q3 (FIGURE_PLAN_FINAL): a L A1/B1/A2 time courses (rows: gradiometers, HG ROI, STG ROI;
two-sided cluster bars; H1/H2 windows); b D per-listener H1 and H2 values (both distances); c I repetition curve;
d A sensor-searchlight topomap (gradiometer A1, H1 window, cluster marked).
Every plotted value is read from v3 result files at run time; annotated numbers go through Fig.num()."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "Fig4"
LAYOUT = {
    "W": 180.0, "H": 138.0, "letter_x": 0.5,
    "a_top": 9.0, "a_left": 13.0, "a_w": 30.0, "a_h": 19.0, "a_gap": 6.0, "a_vgap": 5.0, "a_leg_top": 1.0,
    "b_top": 14.0, "b_left": 127.0, "b_w": 21.0, "b_h": 56.0, "b_gap": 7.0,
    "c_top": 92.0, "c_left": 13.0, "c_w": 36.0, "c_h": 34.0, "c_gap": 12.0,
    "d_top": 90.0, "d_left": 118.0, "d_size": 36.0, "d_cb_w": 1.6, "d_cb_gap": 3.0,
    "sem_alpha": 0.22, "bar_frac": 0.06, "bar_step": 0.07, "ms": 2.4, "pair_lw": 0.5, "jit": 0.0, "c_dx": 0.09,
    "mean_hw": 0.28, "b_title_up": 7.2, "x_pad": 0.5, "b_x_pad": 0.3, "txt_y": 1.02,
}
DIST = {"crossnobis": "M2", "correlation": "M1"}
DIST_LABEL = {"crossnobis": "crossnobis", "correlation": "correlation"}
ROW_LABEL = {"grad": "gradiometers", "HG": "HG ROI", "STG": "STG ROI"}


def tc_get(gs, gsrc, row, dist, model):
    if row == "grad":
        return gs["time_courses_meg"][f"olc/grad/prho_{dist}_{model}"], FL.GROUP / "group_sensor.json", \
            f"time_courses_meg/olc/grad/prho_{dist}_{model}"
    return gsrc["meg_time_courses"][f"olc/{row}/prho_{dist}_{model}"], FL.GROUP / "group_source.json", \
        f"meg_time_courses/olc/{row}/prho_{dist}_{model}"


def panel_a(fig, F, gs, gsrc, L, alpha_cl):
    w = gs["windows"]
    xc = FL.win_centres(w)
    models = gs["hypotheses"]["H1/olc/crossnobis"]["model"], gs["hypotheses"]["H2/olc/crossnobis"]["model"]
    models = list(models) + [m for m in ["A2"] if m not in models]
    span = {gs["hypotheses"]["H1/olc/crossnobis"]["model"]: ("H1", gs["hypotheses"]["H1/olc/crossnobis"]["windows_ms"]),
            gs["hypotheses"]["H2/olc/crossnobis"]["model"]: ("H2", gs["hypotheses"]["H2/olc/crossnobis"]["windows_ms"])}
    rows = ["grad", "HG", "STG"]
    drawn = {}
    grid = {}
    for ri, row in enumerate(rows):
        for ci, model in enumerate(models):
            ax = FL.axes_mm(fig, L["a_left"] + ci * (L["a_w"] + L["a_gap"]), L["a_top"] + ri * (L["a_h"] + L["a_vgap"]),
                            L["a_w"], L["a_h"])
            grid.setdefault(row, []).append(ax)
            ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
            ax.axvline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
            if model in span:
                hname, wins = span[model]
                ax.axvspan(wins[0][0], wins[-1][1], color=FL.STYLE["span"], lw=0, zorder=0)
                if ri == 0:
                    ax.text(wins[0][0], 1, hname, transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                            fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
            for dist in DIST:
                d, src, fld = tc_get(gs, gsrc, row, dist, model)
                m, se = np.asarray(d["mean"], float), np.asarray(d["sem"], float)
                c = FL.COLOURS[DIST[dist]]
                ax.fill_between(xc, m - se, m + se, color=c, alpha=L["sem_alpha"], lw=0)
                ax.plot(xc, m, color=c, lw=FL.STYLE["lw_data"])
                drawn[f"{row}|{model}|{dist}"] = {"src": src, "field": fld, "n": d["n"], "n_signs": d["n_signs"],
                                                  "threshold_t": d["threshold_t"], "clusters": d["clusters"]}
            ax.set_xlim(w[0][0], w[-1][1])
            if ri == 0:
                ax.set_title(model, fontsize=FL.STYLE["fs_label"], fontweight="bold", pad=FL.STYLE["fs_tick"])
            if ci == 0:
                ax.set_ylabel(f"{ROW_LABEL[row]}\npartial ρ")
            if ri == len(rows) - 1:
                ax.set_xlabel("time (ms)")
            else:
                ax.tick_params(labelbottom=False)
            FL.clean(ax)
    # shared y per row, then cluster bars at the top of each axis
    out = {}
    for row, axs in grid.items():
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
        rng = hi - lo
        hi2 = hi + rng * L["bar_frac"] * len(DIST)
        for ci, a in enumerate(axs):
            a.set_ylim(lo, hi2)
            a.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if ci:
                a.tick_params(labelleft=False)
            model = models[ci]
            for k, dist in enumerate(DIST):
                info = drawn[f"{row}|{model}|{dist}"]
                y = hi2 - rng * (L["bar_frac"] / 2 + k * L["bar_step"])
                dr = FL.cluster_bars(a, info["clusters"], w, y, FL.COLOURS[DIST[dist]], alpha_cl)
                out[f"{row}|{model}|{dist}"] = {"source": f"{FL.rel(info['src'])}:{info['field']}", "n": info["n"],
                                                "n_signs": info["n_signs"], "cluster_forming_t": info["threshold_t"],
                                                "clusters_drawn": dr, "all_clusters": info["clusters"]}
    return out, models


def panel_b(fig, F, gs, L):
    hyp = gs["hypotheses"]
    out = {}
    axes = []
    for hi, H in enumerate(["H1", "H2"]):
        ax = FL.axes_mm(fig, L["b_left"] + hi * (L["b_w"] + L["b_gap"]), L["b_top"], L["b_w"], L["b_h"])
        axes.append(ax)
        vals = {}
        for di, dist in enumerate(DIST):
            key = f"{H}/olc/{dist}"
            h = hyp[key]
            v = np.asarray(h["per_subject"], float)
            vals[dist] = v
            c = FL.COLOURS[DIST[dist]]
            ax.plot(np.full(len(v), di), v, ls="none", marker="o", ms=L["ms"], mfc="white", mec=c,
                    mew=FL.STYLE["lw_thin"], zorder=3)
            mean = h["mean"]
            ax.plot([di - L["mean_hw"], di + L["mean_hw"]], [mean, mean], color=c, lw=FL.STYLE["lw_max"] * 2,
                    solid_capstyle="butt", zorder=4)
            ptxt = FL.fmt_p(h["p_one_sided"], h["n_signs"])
            npos = int((v > 0).sum())
            lab = f"p = {ptxt}\n{npos}/{len(v)} > 0"
            outward = -1 if di == 0 else 1
            ax.text(di - outward * L["mean_hw"], L["txt_y"], lab, transform=ax.get_xaxis_transform(),
                    ha="right" if di == 0 else "left", va="bottom", fontsize=FL.STYLE["fs_tick"])
            F.num("b", f"p = {ptxt}", h["p_one_sided"], FL.GROUP / "group_sensor.json", f"hypotheses/{key}/p_one_sided")
            F.num("b", f"{npos}/{len(v)}", [npos, len(v)], FL.GROUP / "group_sensor.json",
                  f"hypotheses/{key}/per_subject (count > 0)")
            out[key] = {"mean": mean, "p_one_sided": h["p_one_sided"], "n": h["n"], "n_signs": h["n_signs"],
                        "alpha": h["alpha"], "significant": h["significant"], "role": h.get("role"),
                        "windows_ms": h["windows_ms"], "model": h["model"], "test": h["test"],
                        "correction": h.get("correction"), "subjects": h["subjects"]}
        assert hyp[f"{H}/olc/crossnobis"]["subjects"] == hyp[f"{H}/olc/correlation"]["subjects"]
        for a, b in zip(vals["crossnobis"], vals["correlation"]):
            ax.plot([0, 1], [a, b], color=FL.STYLE["hair"], lw=L["pair_lw"], zorder=1)
        ax.axhline(0, color=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], zorder=0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([DIST_LABEL[d] for d in DIST], rotation=90)
        ax.set_xlim(-L["b_x_pad"] - L["mean_hw"], 1 + L["b_x_pad"] + L["mean_hw"])
        wins = hyp[f"{H}/olc/crossnobis"]["windows_ms"]
        FL.ftext(fig, L["b_left"] + hi * (L["b_w"] + L["b_gap"]) + L["b_w"] / 2, L["b_top"] - L["b_title_up"],
                 f"{H}: {hyp[f'{H}/olc/crossnobis']['model']}, {wins[0][0]}–{wins[-1][1]} ms", ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_label"])
        if hi == 0:
            ax.set_ylabel("mean partial ρ in window (per listener)")
        FL.clean(ax)
    lo = min(a.get_ylim()[0] for a in axes)
    hi_ = max(a.get_ylim()[1] for a in axes)
    for k, a in enumerate(axes):
        a.set_ylim(lo, hi_)
        if k:
            a.tick_params(labelleft=False)
    return out


def clopper_pearson(k, n, level):
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))  # lint: param (Clopper-Pearson bound)
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))  # lint: param (Clopper-Pearson bound)
    return lo, hi


def panel_c(fig, F, gs, c0, L):
    rc = gs["repetition_curve"]
    alpha = gs["hypotheses"]["H1/olc/crossnobis"]["alpha"]
    assert alpha == gs["hypotheses"]["H2/olc/crossnobis"]["alpha"]
    ks = sorted({int(k.split("/k")[1]) for k in rc if "/k" in k})
    cols = rc["columns"]
    # tick label for the largest k: the retained playbacks per word of the participants entering at that k
    kmax = ks[-1]
    subs = rc[f"H1/k{kmax}"]["subjects"]
    rlo = min(c0["members"][s]["v3_single_playback"]["reps_per_word_meg"]["min"] for s in subs)
    rhi = max(c0["members"][s]["v3_single_playback"]["reps_per_word_meg"]["max"] for s in subs)
    ticklabs = [str(k) for k in ks[:-1]] + [f"{rlo}–{rhi}" if rlo != rhi else f"{rhi}"]
    F.num("c", ticklabs[-1], [rlo, rhi], FL.REAL / "C0_inventory.json",
          f"members/<repetition_curve H1/k{kmax} subjects>/v3_single_playback/reps_per_word_meg/{{min,max}}")
    marker = {"H1": "o", "H2": "s"}
    ci_level = F.json(FL.MS_CONFIG)["stats"]["ci_level"]["value"]
    F.num("c", f"{ci_level:.0%} CI", ci_level, FL.MS_CONFIG, "stats/ci_level/value",
          note="manuscript cfg token {{cfg:stats/ci_level/value}}")
    out = {}
    facets = [("mean_effect", "mean partial ρ (all draws)"),
              ("detection_rate", f"fraction of draws with p < {alpha:g}\n(Clopper–Pearson {ci_level:.0%} CI)")]
    F.num("c", f"{alpha:g}", alpha, FL.GROUP / "group_sensor.json", "hypotheses/H1/olc/crossnobis/alpha")
    for fi, (fld, ylab) in enumerate(facets):
        ax = FL.axes_mm(fig, L["c_left"] + fi * (L["c_w"] + L["c_gap"]), L["c_top"], L["c_w"], L["c_h"])
        for ci_, col in enumerate(cols):
            H, model = col.split(":")
            c = FL.COLOURS["M2"]
            dx = (ci_ - (len(cols) - 1) / 2) * 2 * L["c_dx"]
            for xi, k in enumerate(ks):
                e = rc[f"{H}/k{k}"]
                y = e[fld]
                yerr = None
                identical = len(set(e["p_per_draw"])) == 1
                if fld == "detection_rate":
                    n = e["n_valid_draws"]
                    kk = int(round(y * n))
                    assert abs(kk / n - y) < 1e-9  # lint: param (float tolerance)
                    lo, hi = clopper_pearson(kk, n, ci_level)
                    if not identical:
                        yerr = [[y - lo], [hi - y]]
                    out.setdefault(f"{H}/k{k}", {})["detection_ci"] = None if identical else [lo, hi]
                    out[f"{H}/k{k}"]["detections"] = [kk, n]
                ax.errorbar(xi + dx, y, yerr=yerr, fmt=marker[H], ms=L["ms"], color=c, mfc=c if H == "H1" else "white",
                            mec=c, mew=FL.STYLE["lw_thin"], elinewidth=FL.STYLE["lw_thin"], capsize=0,
                            label=f"{H} ({model}, crossnobis)" if xi == 0 else None, zorder=3, clip_on=False)
                out.setdefault(f"{H}/k{k}", {}).update(
                    {"detection_rate": e["detection_rate"], "mean_effect": e["mean_effect"], "n_draws": e["n_draws"],
                     "n_valid_draws": e["n_valid_draws"], "n": e["n"], "draws_identical": identical})
        if fld == "detection_rate":
            ax.set_ylim(0, 1)  # lint: layout (a rate)
        else:
            ax.axhline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ticklabs)
        ax.set_xlim(-L["x_pad"], len(ks) - 1 + L["x_pad"])
        ax.set_xlabel("playbacks per word used")
        ax.set_ylabel(ylab)
        FL.clean(ax)
        if fi == 0:
            ax.legend(loc="upper left", fontsize=FL.STYLE["fs_tick"], handlelength=1.0, borderaxespad=0)
    nd = rc[f"H1/k{ks[0]}"]["n_draws"]
    F.num("c", "draws", nd, FL.GROUP / "group_sensor.json", f"repetition_curve/H1/k{ks[0]}/n_draws (caption fact)")
    return out, ks, ticklabs, alpha, nd, ci_level


def panel_d(fig, F, tz, sl, L, alpha_cl):
    key = "grad/A1/H1"
    res = sl[key]
    t = np.asarray(tz["ssl__grad__A1_H1__mean"], float)
    tt = np.asarray(tz["ssl__grad__A1_H1__t"], float)
    assert np.all(np.sign(t) == np.sign(tt))
    names = [str(c) for c in tz["ch__grad"]]
    stems, pairs = FL.grad_pairs(names)
    pos = np.asarray(tz["pos_mm_mean__grad"], float)
    for p in pairs:
        assert np.allclose(t[p], t[p[0]])   # the searchlight value is shared by the two gradiometers at a site
    tv = np.array([t[p[0]] for p in pairs])
    xy, r = FL.sensor_xy(np.stack([pos[p].mean(0) for p in pairs]))
    sig = [c for c in res["clusters"] if c["p_fwer"] < alpha_cl]
    in_cl = np.zeros(len(pairs), bool)
    for c in sig:
        nodes = set(c["nodes"])
        in_cl |= np.array([any(i in nodes for i in p) for p in pairs])
    m = float(np.max(np.abs(tv)))
    ax = FL.axes_mm(fig, L["d_left"], L["d_top"], L["d_size"], L["d_size"])
    FL.topo(ax, tv, xy, r, FL.CMAP_DIV, (-m, m), mask=in_cl)
    cax = FL.axes_mm(fig, L["d_left"] + L["d_size"] + L["d_cb_gap"], L["d_top"] + L["d_size"] * 0.15,  # lint: layout
                     L["d_cb_w"], L["d_size"] * 0.7)  # lint: layout
    tk = [-FL.floor_sig(m, 2), 0, FL.floor_sig(m, 2)]
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -m, m), "group-mean partial ρ", ticks=tk)
    F.num("d", "/".join(FL.minus(f"{v:g}") for v in tk), m, FL.REAL / "group" / "sensor_searchlight_and_topo.npz",
          "ssl__grad__A1_H1__mean: colour limit = max |mean|; end ticks truncated to 2 significant digits")
    lines = []
    for c in sig:
        ptxt = FL.fmt_p(c["p_fwer"], res["n_signs"])
        lines.append(f"cluster: {c['n_nodes']} gradiometers, p = {ptxt}")
        F.num("d", f"{c['n_nodes']}", c["n_nodes"], FL.GROUP / "group_sensor_sl.json", f"{key}/clusters[*]/n_nodes")
        F.num("d", f"p = {ptxt}", c["p_fwer"], FL.GROUP / "group_sensor_sl.json", f"{key}/clusters[*]/p_fwer")
    FL.ftext(fig, L["d_left"] + L["d_size"] / 2, L["d_top"] + L["d_size"] + 1.0, "\n".join(lines), ha="center",  # lint: layout
             va="top", fontsize=FL.STYLE["fs_tick"])
    FL.ftext(fig, L["d_left"] + L["d_size"] / 2, L["d_top"] - 1.0, f"gradiometer searchlight, A1, "  # lint: layout
             f"{res['window_ms'][0]}–{res['window_ms'][1]} ms", ha="center", va="bottom", fontsize=FL.STYLE["fs_label"])
    return {"key": key, "n": res["n"], "n_signs": res["n_signs"], "radius_mm": res["radius_mm"], "window_ms": res["window_ms"],
            "cluster_forming_t": res["threshold_t"], "clusters": [{k: c[k] for k in ("sign", "n_nodes", "mass", "p_fwer")}
                                                                   for c in res["clusters"]],
            "clusters_marked": len(sig), "colour_limit_abs_mean_partial_rho": m, "test": res["test"],
            "colour": "group-mean partial rho (sensor_searchlight_and_topo.npz ssl__grad__A1_H1__mean); sign equals the "
                      "sign of the stored t map at every site"}


def main():
    F = FL.Fig(STEM, __file__, {"a": "L", "b": "D", "c": "I", "d": "A"})
    L = LAYOUT
    fig = FL.figure(L["W"], L["H"])
    gs = F.json(FL.GROUP / "group_sensor.json")
    gsrc = F.json(FL.GROUP / "group_source.json")
    c0 = F.json(FL.REAL / "C0_inventory.json")
    alpha_cl = FL.cluster_alpha(F, "a")
    a_out, models = panel_a(fig, F, gs, gsrc, L, alpha_cl)
    FL.letter(fig, L["letter_x"], 1.0, "a")  # lint: layout
    handles = [Line2D([], [], color=FL.COLOURS[DIST[d]], lw=FL.STYLE["lw_data"], label=f"{DIST_LABEL[d]} distance")
               for d in DIST]
    signs_drawn = {d["sign"] for v in a_out.values() for d in v["clusters_drawn"]}  # key only the bar styles drawn in 4a
    bar_keys = {"positive": Patch(fc=FL.STYLE["ink2"], ec=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], label="positive cluster"),
                "negative": Patch(fc="white", ec=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], label="negative cluster")}
    assert signs_drawn <= set(bar_keys), signs_drawn
    handles += [bar_keys[k] for k in bar_keys if k in signs_drawn]
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=FL.STYLE["fs_tick"],
               handleheight=0.5, columnspacing=1.5,  # lint: layout
               bbox_to_anchor=(L["a_left"] / L["W"], 1 - L["a_leg_top"] / L["H"]), borderaxespad=0)
    F.panel("a", plotted="Group-mean partial Spearman rho (model RDM vs neural RDM, frozen covariates partialled out) "
                         f"per {gs['windows'][0][1] - gs['windows'][0][0]}-ms window (plotted at window centres), +/- 1 SEM "
                         "across listeners, for the A1, B1 and A2 "
                         "models; rows: gradiometers (sensor RDM), HG and STG ROI source RDMs (MEG, overlap-corrected).",
            n={"gradiometers": gs["n_meg"], "ROIs": gsrc["n_meg"]},
            encodings={"green": "crossnobis distance", "blue": "correlation distance",
                       "grey span": "H1 window (A1 column) and H2 window (B1 column)",
                       "bars above the traces": f"two-sided sign-flip cluster-mass clusters with FWER p < {alpha_cl:g}, "
                                                "one bar per cluster from the start of its first window to the end of its "
                                                "last window (colour = distance); where two clusters' spans touch or "
                                                "overlap, the bars are split at the midpoint and separated by a gap",
                       **{("filled bar" if k == "positive" else "open bar"): f"{k} cluster" for k in sorted(signs_drawn)}},
            cluster_signs_drawn=sorted(signs_drawn),
            cluster_alpha_note="cluster alpha = manuscript cfg stats/alpha (figures/inputs/config_A.json)",
            per_trace=a_out)
    b_out = panel_b(fig, F, gs, L)
    FL.letter(fig, L["b_left"] - 10.0, 1.0, "b")  # lint: layout
    F.panel("b", plotted="Per-listener pre-registered test values: mean partial rho over the H1 (A1) or H2 (B1) windows, "
                         "gradiometers, overlap-corrected, for both distances (crossnobis = the pre-specified distance; "
                         "correlation shown alongside). Thin grey lines join a listener's two values; thick bars = group "
                         "means.", tests=b_out,
            annotation="p = one-sided exact sign-flip p over all 2^N sign patterns (k/N shown at the smallest attainable "
                       "p); count = listeners with a positive value")
    tz = F.npz(FL.GROUP / "sensor_searchlight_and_topo.npz")
    c_out, ks, ticklabs, alpha_h, nd, ci_level = panel_c(fig, F, gs, c0, L)
    FL.letter(fig, L["letter_x"], L["c_top"] - 6.0, "c")  # lint: layout
    F.panel("c", plotted=f"Repetition curve: H1 (A1) and H2 (B1) tests recomputed with k playbacks per word drawn at random "
                         f"({nd} draws per k); left: mean partial rho over draws; right: fraction of draws with one-sided "
                         f"p < {alpha_h:g}, with binomial Clopper-Pearson {ci_level:.0%} CIs over the draws; points only, "
                         "no connecting lines. Where all draws at a k are identical (every word uses all its retained "
                         "playbacks) no CI is drawn.", k=ks, tick_labels=ticklabs, values=c_out,
            note=gs["repetition_curve"]["note"])
    sl = F.json(FL.GROUP / "group_sensor_sl.json")
    alpha_d = FL.cluster_alpha(F, "d")
    d_out = panel_d(fig, F, tz, sl, L, alpha_d)
    FL.letter(fig, L["d_left"] - 8.0, L["c_top"] - 6.0, "d")  # lint: layout
    F.panel("d", plotted="Gradiometer sensor-searchlight group-mean partial rho map (A1 model, H1 window): one value per "
                         "sensor site (the two "
                         "planar gradiometers of a site share one searchlight value), diverging scale centred at 0; "
                         "circles mark the sites of the significant cluster.", searchlight=d_out,
            projection="sphere fit to the participant-mean sensor positions, azimuthal equidistant projection; MNE "
                       "plot_topomap, linear image interpolation, no contours")
    F.save(fig)


if __name__ == "__main__":
    main()
