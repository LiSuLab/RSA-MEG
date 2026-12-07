"""Fig 1 -- design and one listener (FIGURE_PLAN_FINAL): a S pipeline schematic; b L one listener's continuous
signals and word-locked responses; c M that listener's sensor RDM with the A1 and B1 model RDMs (facets of one
panel); d A evoked topomaps of the example listener.
Every plotted value is read from v3 result files at run time; annotated numbers go through Fig.num()."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import figlib as FL  # noqa: E402
import schematics  # noqa: E402

STEM = "Fig1"
LAYOUT = {
    "W": 180.0, "H": 186.0, "a_top": 3.0, "a_h": 71.5, "letter_x": 0.5,
    "b_top": 81.0, "b_left": 13.0, "b_w": 104.0, "b_row_h": 8.6, "b_row_gap": 3.0, "b_words_h": 3.0,
    "b_wl_left": 131.0, "b_wl_w": 47.0, "b_wl_row_h": 9.6, "b_wl_gap": 3.6, "b_wl_pad": 1.6, "b_wl_hdr_up": 1.0,
    "c_top": 139.0, "c_left": 13.0, "c_size": 28.0, "c_gap": 6.0, "c_hdr": 8.0, "c_cb_h": 1.6, "c_cb_gap": 1.8,
    "d_left": 122.0, "d_size": 17.0, "d_gap": 2.6, "d_hdr": 8.0, "d_cb_h": 1.6, "d_cb_gap": 1.0, "d_cb_inset": 2.5,
    "lw_single": 0.5, "lw_trace": 0.5, "a_single": 0.35, "grp_lw": 0.5, "min_grp_label": 4, "row_lab_dx": 0.5,
}
# SI -> display units (unit conversion factors, not results)
UNITS = {"grad": (1e13, "fT/cm"), "mag": (1e15, "fT"), "eeg": (1e6, "µV")}  # lint: param (unit conversion)
MS_PER_S = 1e3  # lint: param (unit conversion)
EXAMPLE = FL.REAL / "C2C6_example_E9.npz"
SENSOR_LABEL = {"grad": "gradiometer", "mag": "magnetometer", "eeg": "EEG"}


def panel_b(fig, F, ex, prov, L):
    times = np.asarray(ex["times"], float)
    fs = int(round(1 / np.median(np.diff(times))))
    marks = np.asarray(ex["target_marks_200hz"], int)
    words = [str(w) for w in ex["target_words"]]
    sp = np.asarray(ex["speech_48k"], float)
    sfs = int(ex["speech_fs"])
    nbin = sfs // fs
    nb = len(sp) // nbin
    blk = sp[: nb * nbin].reshape(nb, nbin)
    tb = (np.arange(nb) + 0.5) * nbin / sfs  # lint: param (numerical constant, not data)
    rows = [("speech", None), ("grad", "trace_grad"), ("mag", "trace_mag"), ("eeg", "trace_eeg")]
    n = len(np.asarray(ex["trace_grad"]))
    t = np.arange(n) / fs
    axes = []
    top = L["b_top"] + L["b_words_h"]
    for i, (key, fld) in enumerate(rows):
        ax = FL.axes_mm(fig, L["b_left"], top + i * (L["b_row_h"] + L["b_row_gap"]), L["b_w"], L["b_row_h"])
        for m in marks:
            ax.axvspan(m / fs + times[0], m / fs + times[-1], color=FL.STYLE["span"], lw=0, zorder=0)
        if key == "speech":
            ax.fill_between(tb, blk.min(1), blk.max(1), color=FL.STYLE["ink"], lw=0)
            lim = np.abs(blk).max()
            ax.set_ylim(-lim, lim)
            ax.set_yticks([])
            ax.set_ylabel("speech", rotation=0, ha="right", va="center")
        else:
            u, unit = UNITS[key]
            y = np.asarray(ex[fld], float) * u
            ax.plot(t, y, color=FL.STYLE["ink"], lw=L["lw_trace"])
            lim = np.abs(y).max()
            ax.set_ylim(-lim, lim)
            sym_ticks(ax, lim)
            ax.set_ylabel(unit, labelpad=1)
            ax.text(0, 1, f"{SENSOR_LABEL[key]} {prov['channels'][key]}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        ax.set_xlim(0, t[-1])
        FL.clean(ax, left=key != "speech", bottom=(i == len(rows) - 1))
        axes.append(ax)
    axes[-1].set_xlabel("time from segment start (s)")
    for m, w in zip(marks, words):
        axes[0].text(m / fs, 1, w, transform=axes[0].get_xaxis_transform(), ha="left", va="bottom",
                     fontsize=FL.STYLE["fs_tick"], style="italic")
    seg = prov["segment_story_s"]
    F.num("b", "segment", seg, EXAMPLE, "provenance_json/segment_story_s",
          note="story time of the plotted segment (caption fact only)")
    F.num("b", ", ".join(words), words, EXAMPLE, "target_words")
    # word-locked responses
    wl = []
    for i, key in enumerate(["grad", "mag", "eeg"]):
        u, unit = UNITS[key]
        Wd = np.asarray(ex[f"word_locked_{key}_olc"], float) * u
        ax = FL.axes_mm(fig, L["b_wl_left"], top + L["b_wl_pad"] + i * (L["b_wl_row_h"] + L["b_wl_gap"]), L["b_wl_w"],
                        L["b_wl_row_h"])
        tm = times * MS_PER_S
        for row in Wd:
            ax.plot(tm, row, color=FL.STYLE["hair"], lw=L["lw_single"], alpha=L["a_single"])
        ax.plot(tm, Wd.mean(0), color=FL.STYLE["ink"], lw=FL.STYLE["lw_data"])
        ax.axvline(0, color=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], ls=(0, (2, 1)))
        ax.set_xlim(tm[0], tm[-1])
        lim = np.abs(Wd).max()
        ax.set_ylim(-lim, lim)
        sym_ticks(ax, lim)
        ax.set_ylabel(unit, labelpad=1)
        ax.text(0, 1, SENSOR_LABEL[key], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        FL.clean(ax, bottom=(i == 2))
        wl.append({"sensor": key, "n_words": int(Wd.shape[0]), "unit": unit})
    ax.set_xlabel("time from word onset (ms)")
    FL.ftext(fig, L["b_wl_left"], L["b_top"] - L["b_wl_hdr_up"], f"word-locked, {wl[0]['n_words']} words (overlap-corrected)",
             ha="left", va="top", fontsize=FL.STYLE["fs_tick"])
    F.num("b", str(wl[0]["n_words"]), wl[0]["n_words"], EXAMPLE,
          "word_locked_grad_olc.shape[0]")
    F.panel("b", plotted="Left: one listener's (E9) continuous recording over one story segment: speech waveform "
                         "(min/max per sensor sample, i.e. per 1/fs bin), and one gradiometer, magnetometer and EEG "
                         "channel; grey spans = the analysed epoch around each of the target words in the segment "
                         "(labelled). Right: word-locked responses of the same channels, one thin line per target word "
                         "(mean over that word's playbacks), black = mean over words.",
            channels=prov["channels"], segment_story_s=seg, target_words=words, sampling_hz=fs,
            epoch_s=[float(times[0]), float(times[-1])], version="overlap-corrected (olc) word-locked responses; the "
            "uncorrected versions are in the same file and not shown", units={k: v[1] for k, v in UNITS.items()},
            source="real/results/C2C6_example_E9.npz")
    return axes


def sym_ticks(ax, lim):
    """Symmetric 'nice' ticks strictly inside the limits (no hidden out-of-range tick labels)."""
    tv = MaxNLocator(nbins=2, symmetric=True).tick_values(-lim, lim)
    ax.set_yticks([v for v in tv if abs(v) <= lim])


floor_sig = FL.floor_sig


def ordered_square(vec, order):
    M = squareform(np.asarray(vec, float))
    M = M[np.ix_(order, order)]
    np.fill_diagonal(M, np.nan)
    return M


def rank_square(vec, order):
    r = rankdata(np.asarray(vec, float)) / len(vec)
    return ordered_square(r, order)


def panel_c(fig, F, ex, tok, gs, L, subject):
    manner = [t["manner"] for t in tok]
    cats = sorted(set(manner))
    order = np.array(sorted(range(len(tok)), key=lambda i: (cats.index(manner[i]), tok[i]["condition_index"])))
    h1 = gs["H1_windows"]
    w = gs["windows"]
    h1_ms = [w[h1[0]][0], w[h1[-1]][1]]
    F.num("c", f"{h1_ms[0]}–{h1_ms[1]} ms", h1_ms, FL.GROUP / "group_sensor.json",
          "windows[H1_windows[0]][0], windows[H1_windows[-1]][1]")
    facets = [(f"{subject} sensor RDM", f"gradiometers, crossnobis,\nmean of H1 windows ({h1_ms[0]}–{h1_ms[1]} ms)",
               "sensor_rdm_grad_crossnobis_H1mean"),
              ("A1 model RDM", "onset acoustics", "model_rdm_A1"),
              ("B1 model RDM", "manner of articulation", "model_rdm_B1")]
    bounds = np.cumsum([manner.count(c) for c in cats])[:-1]
    for j, (title, sub, key) in enumerate(facets):
        x = L["c_left"] + j * (L["c_size"] + L["c_gap"])
        ax = FL.axes_mm(fig, x, L["c_top"] + L["c_hdr"], L["c_size"], L["c_size"])
        M = rank_square(ex[key], order)
        ax.imshow(M, cmap=FL.CMAP_SEQ, vmin=0, vmax=1, interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=L["grp_lw"])  # lint: layout (cell-edge offset of an image grid)
            ax.axvline(b - 0.5, color="white", lw=L["grp_lw"])  # lint: layout (cell-edge offset of an image grid)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        FL.ftext(fig, x + L["c_size"] / 2, L["c_top"], title, ha="center", va="top", fontsize=FL.STYLE["fs_label"],
                 fontweight="bold")
        FL.ftext(fig, x + L["c_size"] / 2, L["c_top"] + L["c_hdr"] - 0.3, sub, ha="center", va="bottom",  # lint: layout
                 fontsize=FL.STYLE["fs_tick"])
        if j == 0:
            starts = np.r_[0, bounds]
            ends = np.r_[bounds, len(order)]
            for c, s0, s1 in zip(cats, starts, ends):
                if s1 - s0 >= L["min_grp_label"]:
                    ax.text(-1, (s0 + s1 - 1) / 2, c, ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
    cax = FL.axes_mm(fig, L["c_left"] + 2 * (L["c_size"] + L["c_gap"]), L["c_top"] + L["c_hdr"] + L["c_size"]
                     + L["c_cb_gap"], L["c_size"], L["c_cb_h"])
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_SEQ, 0, 1), "dissimilarity rank / number of pairs", ticks=[0, 1],
            orientation="horizontal")
    counts = {c: manner.count(c) for c in cats}
    F.panel("c", plotted="Representational dissimilarity matrices over the target words, each shown as the rank of each "
                         "word pair's dissimilarity divided by the number of pairs (diagonal blank). Facet 1: the example "
                         "listener's gradiometer crossnobis RDM averaged over the H1 windows; facets 2-3: the frozen A1 "
                         "and B1 model RDMs.",
            ordering="words grouped by manner class (token_table.json 'manner'; classes in alphabetical order, words by "
                     "condition index within a class); white lines = class boundaries; classes with fewer than "
                     f"{L['min_grp_label']} words are not labelled",
            manner_counts=counts, h1_window_ms=h1_ms, source="real/results/C2C6_example_E9.npz "
            "(sensor_rdm_grad_crossnobis_H1mean, model_rdm_A1, model_rdm_B1); real/models/token_table.json")


def panel_d(fig, F, topo_npz, gs, L, subject, ex_times):
    h1 = gs["H1_windows"]
    w = gs["windows"]
    span = [w[h1[0]][0], w[h1[-1]][1]]
    out = {}
    tz = topo_npz
    subs = [str(s) for s in tz["subjects__grad"]]
    si = subs.index(subject)
    ev_g = np.asarray(tz["evoked_per_participant__grad"][si], float)
    names_g = [str(c) for c in tz["ch__grad"]]
    keys, pairs = FL.grad_pairs(names_g)
    rms = np.sqrt(np.stack([(ev_g[p] ** 2).mean(0) for p in pairs]))
    assert ev_g.shape[1] == len(ex_times)
    gfp = np.sqrt((rms ** 2).mean(0))
    sel = (ex_times >= span[0]) & (ex_times <= span[1])
    ti = np.flatnonzero(sel)[np.argmax(gfp[sel])]
    lat = ex_times[ti]
    F.num("d", f"{lat:.0f} ms", lat, FL.REAL / "group" / "sensor_searchlight_and_topo.npz",
          f"evoked_per_participant__grad[{subject}]: argmax over the H1 span of the RMS over combined gradiometer pairs",
          note="time axis = C2C6_example_E9.npz 'times' (same epoch, same sample count, asserted)")
    pos_g = np.asarray(tz["pos_mm_mean__grad"], float)
    pos_pairs = np.stack([pos_g[p].mean(0) for p in pairs])
    facets = [("grad", "gradiometers", rms[:, ti] * UNITS["grad"][0], pos_pairs, "seq")]
    ev_m = np.asarray(tz["evoked_per_participant__mag"][[str(s) for s in tz["subjects__mag"]].index(subject)], float)
    facets.append(("mag", "magnetometers", ev_m[:, ti] * UNITS["mag"][0], np.asarray(tz["pos_mm_mean__mag"], float), "div"))
    subs_e = [str(s) for s in tz["subjects__eeg"]]
    if subject in subs_e:
        ev_e = np.asarray(tz["evoked_per_participant__eeg"][subs_e.index(subject)], float)
        facets.append(("eeg", "EEG", ev_e[:, ti] * UNITS["eeg"][0], np.asarray(tz["pos_mm_mean__eeg"], float), "div"))
    for j, (key, title, val, pos, kind) in enumerate(facets):
        x = L["d_left"] + j * (L["d_size"] + L["d_gap"])
        ax = FL.axes_mm(fig, x, L["c_top"] + L["d_hdr"], L["d_size"], L["d_size"])
        xy, r = FL.sensor_xy(pos)
        if kind == "seq":
            vlim = (0, float(np.max(val)))
            cmap = FL.CMAP_SEQ
        else:
            m = float(np.max(np.abs(val)))
            vlim = (-m, m)
            cmap = FL.CMAP_DIV
        FL.topo(ax, val, xy, r, cmap, vlim)
        FL.ftext(fig, x + L["d_size"] / 2, L["c_top"] + L["d_hdr"] - 0.3, title, ha="center", va="bottom",  # lint: layout
                 fontsize=FL.STYLE["fs_tick"])
        cax = FL.axes_mm(fig, x + L["d_cb_inset"], L["c_top"] + L["d_hdr"] + L["d_size"] + L["d_cb_gap"],
                         L["d_size"] - 2 * L["d_cb_inset"], L["d_cb_h"])
        tk = [floor_sig(vlim[0]), floor_sig(vlim[1])] if kind == "div" else [0, floor_sig(vlim[1])]
        lab = UNITS[key][1] + (" (pair RMS)" if kind == "seq" else "")
        FL.cbar(fig, cax, FL.scalar_mappable(cmap, *vlim), lab, ticks=tk, orientation="horizontal")
        F.num("d", " / ".join(FL.minus(f"{v:g}") for v in tk), list(vlim), FL.REAL / "group" / "sensor_searchlight_and_topo.npz",
              f"evoked_per_participant__{key}[{subject}] at the latency above: colour limits (max |value|); end ticks "
              "truncated to 2 significant digits")
        out[key] = {"vlim": list(vlim), "n_sensors": int(len(val))}
    FL.ftext(fig, L["d_left"], L["c_top"], f"{subject}, evoked response at {lat:.0f} ms", ha="left", va="top",
             fontsize=FL.STYLE["fs_label"], fontweight="bold")
    F.panel("d", plotted=f"Evoked (word-averaged) field of the example listener {subject} at the latency of the largest "
                         "gradiometer RMS within the H1 span; gradiometers as the RMS of each planar pair (sequential "
                         "scale), magnetometers and EEG signed (diverging scale centred at zero).",
            latency_ms=float(lat), h1_span_ms=span, facets=out,
            projection="sphere fit to the participant-mean sensor positions, azimuthal equidistant projection; "
                       "MNE plot_topomap with linear image interpolation, no contours",
            source="real/results/group/sensor_searchlight_and_topo.npz (evoked_per_participant__*, pos_mm_mean__*, ch__grad)")


def main():
    F = FL.Fig(STEM, __file__, {"a": "S", "b": "L", "c": "M", "d": "A"})
    L = LAYOUT
    fig = FL.figure(L["W"], L["H"])
    axa = FL.axes_mm(fig, 0, L["a_top"], L["W"], L["a_h"])
    sa = schematics.fig1a(axa, F, L["W"], L["a_h"])
    FL.letter(fig, L["letter_x"], 1.0, "a")  # lint: layout
    FL.ftext(fig, L["W"] - 0.5, 1.0, "schematic", ha="right", va="top", style="italic", color=FL.STYLE["ink2"],  # lint: layout
             fontsize=FL.STYLE["fs_tick"])
    F.panel("a", plotted="Pipeline schematic (design only, not data): story-data branch (Q3) and simulation branch "
                         "(Q1, Q2).",
            source="playbacks: figures/inputs/METHODS_FACTS_REPS.json and METHODS_FACTS_COHORT.json (registered Methods "
                   "facts; checked against their source real/results/C0_inventory.json); cohort N: group_sensor.json / "
                   "group_source.json; words: real/models/token_table.json; windows: group_sensor.json; simulation design: "
                   "sim/code/sim_config.json (the run config), compute_plan.json, B0_inventory.json; null calibration: "
                   "thresholds_meg.json (incl. round 2) and manifest_null_meg.json",
            playbacks_per_word={k: v for k, v in sa["playbacks_per_word"].items() if k != "definition"},
            playbacks_definition=sa["playbacks_per_word"]["definition"],
            null_calibration_round2={k: sa["null_recalibration_round2"][k] for k in ("keys", "round", "n_cal", "n_val", "rule")},
            method_names={"U3": "neighbourhood variance map"})
    ex = F.npz(EXAMPLE)
    subject = EXAMPLE.stem.split("_")[-1]
    import json as _json
    prov = _json.loads(str(ex["provenance_json"]))
    gs = F.json(FL.GROUP / "group_sensor.json")
    tok = F.json(schematics.TOKENS)
    panel_b(fig, F, ex, prov, L)
    FL.letter(fig, L["letter_x"], L["b_top"] - 2.0, "b")  # lint: layout
    panel_c(fig, F, ex, tok, gs, L, subject)
    FL.letter(fig, L["letter_x"], L["c_top"] - 1.0, "c")  # lint: layout
    tz = F.npz(FL.REAL / "group" / "sensor_searchlight_and_topo.npz")
    panel_d(fig, F, tz, gs, L, subject, np.asarray(ex["times"], float) * MS_PER_S)
    FL.letter(fig, L["d_left"] - 4.0, L["c_top"] - 1.0, "d")  # lint: layout
    F.save(fig, extra={"schematic": sa})


if __name__ == "__main__":
    main()
