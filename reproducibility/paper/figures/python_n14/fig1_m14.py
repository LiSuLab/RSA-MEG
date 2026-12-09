# fig1_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/fig1.py (md5 91101c00b1c00ad6dd25cd6ccb3b4550); substitutions in figures/v4/code_m14/COPIES.json.
"""fig1.py -- EXEC-FIGD v4 Fig 1 (180 x 150 mm). FIG_SPEC_V4 r1 §3 Fig 1 + S1 alignment (MJ4 footprints).
Derived from v3 figures/code/fig1.py (md5 76cf6f09...; panels a, b top and c reused, re-laid out):
  a S  v2 Figure 1 schematic, unchanged image, white margin cropped (PI exemption)        box (0, 4) 88 x 84.35
  b L  top: DV-C18 example listener's continuous recording (E13; copy of example_participant.py, K1);
       bottom: group word-locked curves (grad pair RMS, mag RMS, EEG GFP), mean +- s.e.m.   box (92, 4) 88 x 96
  c M  group-mean H1 gradiometer crossnobis RDM with the A1 and B1 model RDMs (rank display) box (0, 92) 88 x 40
  d A  EXEC-FIG map package Fig1d via draw_spec                                              box (92, 106) 88 x 42
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, FuncFormatter  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "Fig1"
W, H = 180.0, 150.0
BOX = {"a": (0.0, 4.0, 88.0, 84.35), "b": (92.0, 4.0, 88.0, 96.0), "c": (0.0, 92.0, 88.0, 40.0),
       "d": (92.0, 106.0, 88.0, 42.0)}
L = {"b_left": 104.5, "b_w": 73.5, "sp_top": 9.0, "sp_h": 5.5, "tr_h": 6.6, "tr_gap": 3.4,
     "g_top": 56.5, "g_h": 8.6, "g_gap": 3.8, "c_left": 10.5, "c_size": 23.5, "c_gap": 3.0, "c_hdr": 6.3,
     "c_cb_gap": 1.4, "c_cb_h": 1.4, "lw_trace": 0.5, "grp_lw": 0.5, "min_grp_label": 4, "hdr_dy": 0.3}
UNITS = {"grad": (1e13, "fT/cm"), "mag": (1e15, "fT"), "eeg": (1e6, "µV")}  # unit conversion
SENSOR = {"grad": "gradiometer", "mag": "magnetometer", "eeg": "EEG"}
V2_FIG1 = FL.FIGDIR / "inputs" / "v2_Figure1_RDM_schematic.png"
P1 = FL.PANELS / "Fig1"
DV = P1 / "dvc18_example_listener.json"
CURVES = P1 / "fig1b_group_curves.values.json"
RDMV = P1 / "fig1c_rdm.values.json"
GRDM = P1 / "fig1c_group_H1_rdm.npz"
GS = FL.GROUP / "group_sensor.json"
TOKENS = FL.V / "real" / "models" / "token_table.json"
MODELS = FL.V / "real" / "models" / "models_frozen_v2.npz"


def v2_crop(F):
    p = F.add(V2_FIG1)
    img = plt.imread(str(p))
    rgb = img[..., :3]
    ink = (rgb < 1.0).any(-1)
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    crop = rgb[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    return crop, {"source": FL.rel(p), "source_md5": F.inputs[str(p)], "source_px": [int(img.shape[1]), int(img.shape[0])],
                  "crop_px": {"rows": [int(rows[0]), int(rows[-1])], "cols": [int(cols[0]), int(cols[-1])]}}


def sym_ticks(ax, lim):
    tv = MaxNLocator(nbins=2, symmetric=True).tick_values(-lim, lim)
    ax.set_yticks([v for v in tv if abs(v) <= lim])


def panel_a(fig, F, crop, meta):
    x0, y0, w, h = BOX["a"]
    hh = w * crop.shape[0] / crop.shape[1]
    assert abs(hh - h) < 0.01, hh
    ax = FL.axes_mm(fig, x0, y0, w, hh)
    ax.imshow(crop, interpolation="antialiased")
    ax.set_axis_off()
    F.panel("a", family="S", plotted="the v2 Figure 1 schematic (computing brain-data RDMs), reproduced from its source "
            "image without edits; only the uniform white margin is cropped (as v3 Fig 1a)", shown_mm=[w, round(hh, 2)],
            exemption="PI exemption (brief §2; synthesis §9)", **meta)


def panel_b(fig, F, ex, exprov, dv, cv, gs):
    x0, y0 = BOX["b"][:2]
    times = np.asarray(ex["times"], float)
    fs = int(round(1 / np.median(np.diff(times))))
    marks = np.asarray(ex["target_marks_200hz"], int)
    words = [str(w) for w in ex["target_words"]]
    sp = np.asarray(ex["speech_48k"], float)
    sfs = int(ex["speech_fs"])
    nbin = sfs // fs
    nb = len(sp) // nbin
    blk = sp[: nb * nbin].reshape(nb, nbin)
    tb = (np.arange(nb) + 0.5) * nbin / sfs
    n = len(np.asarray(ex["trace_grad"]))
    t = np.arange(n) / fs
    rows = [("speech", None), ("grad", "trace_grad"), ("mag", "trace_mag"), ("eeg", "trace_eeg")]
    axes = []
    y = L["sp_top"]
    for i, (key, fld) in enumerate(rows):
        h = L["sp_h"] if key == "speech" else L["tr_h"]
        ax = FL.axes_mm(fig, L["b_left"], y, L["b_w"], h)
        for m in marks:
            ax.axvspan(m / fs + times[0], m / fs + times[-1], color=FL.STYLE["span"], lw=0, zorder=0)
        if key == "speech":
            ax.fill_between(tb, blk.min(1), blk.max(1), color=FL.STYLE["ink"], lw=0)
            lim = np.abs(blk).max()
            ax.set_ylim(-lim, lim)
            ax.set_yticks([])
            ax.set_ylabel("speech", rotation=0, ha="right", va="center", labelpad=1.5)
        else:
            u, unit = UNITS[key]
            yv = np.asarray(ex[fld], float) * u
            ax.plot(t, yv, color=FL.STYLE["ink"], lw=L["lw_trace"])
            lim = np.abs(yv).max()
            ax.set_ylim(-lim, lim)
            sym_ticks(ax, lim)
            ax.set_ylabel(unit, labelpad=1)
            ax.text(0, 1, f"{dv['winner']}, {SENSOR[key]} {exprov['channels'][key]}", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        ax.set_xlim(0, t[-1])
        FL.clean(ax, left=key != "speech", bottom=(i == len(rows) - 1))
        axes.append(ax)
        y += h + L["tr_gap"]
    axes[-1].set_xlabel("time from segment start (s)", labelpad=1)
    fig.align_ylabels(axes[1:])
    mid = (times[0] + times[-1]) / 2
    labs = [axes[0].text(m / fs + mid, 1, w, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                         fontsize=FL.STYLE["fs_tick"], style="italic") for m, w in zip(marks, words)]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax_bb = axes[0].get_window_extent(r)
    for lab in labs:
        bb = lab.get_window_extent(r)
        if bb.x1 > ax_bb.x1 or bb.x0 < ax_bb.x0:
            end = 1 if bb.x1 > ax_bb.x1 else 0
            lab.set_transform(axes[0].transAxes)
            lab.set_position((end, 1))
            lab.set_ha("right" if end else "left")
    S = dv["winner"]
    exf = P1 / f"C2C6_example_{S}.npz"
    F.nk("b", f"{S}", S, DV, "winner", derivation="DV-C18 primary rule (leave-one-out pair-RMS field r, largest among the "
         f"{len(dv['candidates'])} dual-system listeners)")
    for k in ("grad", "mag", "eeg"):
        F.nk("b", f"{SENSOR[k]} {exprov['channels'][k]}", exprov["channels"][k], exf, f"provenance_json/channels/{k}",
             derivation="channel selection rule of the frozen example_participant.py (copy, validated on E9)")
    F.nk("b", "segment (not printed)", exprov["segment_story_s"], exf, "provenance_json/segment_story_s")
    # ---- bottom: group curves
    tm = np.asarray(cv["times_ms"], float)
    gax = []
    yg = L["g_top"]
    nkey = {"grad": "n_meg", "mag": "n_meg", "eeg": "n_eeg"}
    lab = {"grad": "gradiometers, pair RMS", "mag": "magnetometers, RMS", "eeg": "EEG, GFP"}
    for i, k in enumerate(("grad", "mag", "eeg")):
        c = cv["curves"][k]
        m, s = np.asarray(c["mean"], float), np.asarray(c["sem"], float)
        Nk = int(gs[nkey[k]])
        assert Nk == c["n"], (k, Nk, c["n"])
        col = FL.MOD["EEG" if k == "eeg" else "MEG"]
        ax = FL.axes_mm(fig, L["b_left"], yg, L["b_w"], L["g_h"])
        ax.fill_between(tm, m - s, m + s, color=col, alpha=FL.STYLE.get("sem_alpha", 0.22), lw=0)
        ax.plot(tm, m, color=col, lw=FL.STYLE["lw_data"], ls=FL.MOD_LS["EEG" if k == "eeg" else "MEG"])
        ax.axvline(0, color=FL.STYLE["ink2"], lw=FL.STYLE["lw_thin"], ls=(0, (2, 1)))
        ax.set_xlim(tm[0], tm[-1])
        top = float((m + s).max())
        ax.set_ylim(0, top * (1.32 if k == "grad" else 1.08))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=False))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: FL.minus(f"{v:g}")))
        ax.set_ylabel(c["unit"], labelpad=1)
        ntxt = F.key("b", f"N = {Nk}", Nk, FL.num_key(FL.GS_REL, [nkey[k]]))
        ax.text(0, 1, f"{lab[k]}, {ntxt}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        FL.clean(ax, bottom=(k == "eeg"))
        if k == "grad":
            pk = cv["curves"]["grad"]["argmax_ms"]
            ax.plot([pk, pk], [0, top * 1.16], color=FL.STYLE["ink"], lw=FL.STYLE["lw_thin"])
            ax.text(pk + 6, top * 1.31, F.key("b", f"{pk:g} ms", pk, "chk.fig.fig1d.gfp_peak_ms.mean_of_rms"), ha="left",
                    va="top", fontsize=FL.STYLE["fs_tick"])
        F.nk("b", f"{k} group curve (drawn)", {"n": c["n"], "max_mean": float(m.max())}, CURVES, f"curves/{k}",
             derivation="drawn: curves/<k>/mean +- curves/<k>/sem; value = {n, max of mean}")
        gax.append(ax)
        yg += L["g_h"] + L["g_gap"]
    gax[-1].set_xticks([-200, 0, 200, 400, 600], labels=["−200", "0", "200", "400", "600"])
    gax[-1].set_xlabel("time from word onset (ms)", labelpad=1)
    fig.align_ylabels(gax)
    F.panel("b", family="L", plotted="Top: the DV-C18 example listener's continuous recording over the pre-specified story "
            "segment (speech waveform as min/max per sensor sample; one gradiometer, magnetometer and EEG channel chosen by "
            "the frozen rule); grey spans = the analysed epochs of the five target words. Bottom: group word-locked "
            "overlap-corrected responses, mean ± 1 s.e.m. over listeners: gradiometers (per listener the mean over the 102 "
            "sites of the planar-pair RMS), magnetometers (per-listener RMS over 102 sensors), EEG (per-listener GFP, SD "
            "over 64 average-referenced electrodes). The vertical ink line marks the gradiometer curve's maximum.",
            definition=cv["definitions"], N={"grad": cv["curves"]["grad"]["n"], "mag": cv["curves"]["mag"]["n"],
                                              "eeg": cv["curves"]["eeg"]["n"]},
            example_listener={"id": S, "rule": dv["definition"], "r_candidates": dv["results"]["primary_pairRMS_full_epoch_LOO"]["r_candidates"],
                              "winner_changes_under_variant": dv["winner_changes_under_variant"],
                              "values_file": FL.rel(DV), "extraction": "copy of frozen real/code/example_participant.py "
                              "(md5 4abab0ce...), validated on E9: reproduces real/results/C2C6_example_E9.npz exactly",
                              "trace_file": FL.rel(exf)},
            colours={"MEG rows": FL.MOD["MEG"], "EEG row": FL.MOD["EEG"]}, sem_alpha=0.22,
            values_files=[FL.rel(CURVES), FL.rel(DV)])


def ordered_square(vec, order):
    M = squareform(np.asarray(vec, float))
    M = M[np.ix_(order, order)]
    np.fill_diagonal(M, np.nan)
    return M


def rank_square(vec, order):
    r = rankdata(np.asarray(vec, float)) / len(vec)
    return ordered_square(r, order)


def panel_c(fig, F, grp, mz, tok, gs, rv):
    x0, y0 = BOX["c"][:2]
    manner = [t["manner"] for t in tok]
    cats = sorted(set(manner))
    order = np.array(sorted(range(len(tok)), key=lambda i: (cats.index(manner[i]), tok[i]["condition_index"])))
    h1 = gs["H1_windows"]
    w = gs["windows"]
    a0 = F.key("c", str(w[h1[0]][0]), w[h1[0]][0], FL.num_key(FL.GS_REL, ["windows", h1[0], 0]))
    a1 = F.key("c", str(w[h1[-1]][1]), w[h1[-1]][1], FL.num_key(FL.GS_REL, ["windows", h1[-1], 1]))
    N = int(gs["n_meg"])
    assert N == rv["n"]
    ntxt = F.key("c", f"N = {N}", N, FL.num_key(FL.GS_REL, ["n_meg"]))
    facets = [("gradiometer RDM, group", f"crossnobis, H1 ({a0}–{a1} ms)", grp),
              ("A1 model RDM", "onset acoustics", np.asarray(mz["rdm_A1"], float)),
              ("B1 model RDM", "word-initial manner", np.asarray(mz["rdm_B1"], float))]
    bounds = np.cumsum([manner.count(c) for c in cats])[:-1]
    top = y0 + 0.4
    for j, (title, sub, vec) in enumerate(facets):
        x = L["c_left"] + j * (L["c_size"] + L["c_gap"])
        ax = FL.axes_mm(fig, x, top + L["c_hdr"], L["c_size"], L["c_size"])
        M = rank_square(vec, order)
        ax.imshow(M, cmap=FL.CMAP_SEQ, vmin=0, vmax=1, interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=L["grp_lw"])
            ax.axvline(b - 0.5, color="white", lw=L["grp_lw"])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        FL.ftext(fig, x + L["c_size"] / 2, top, title, ha="center", va="top", fontsize=FL.STYLE["fs_label"])
        FL.ftext(fig, x + L["c_size"] / 2, top + L["c_hdr"] - L["hdr_dy"], sub, ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_tick"])
        if j == 0:
            FL.ftext(fig, x, top + L["c_hdr"] + L["c_size"] + L["c_cb_gap"], ntxt, ha="left", va="top",
                     fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
            starts = np.r_[0, bounds]
            ends = np.r_[bounds, len(order)]
            for c, s0, s1 in zip(cats, starts, ends):
                if s1 - s0 >= L["min_grp_label"]:
                    ax.text(-1, (s0 + s1 - 1) / 2, c, ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
    cy = top + L["c_hdr"] + L["c_size"] + L["c_cb_gap"]
    cax = FL.axes_mm(fig, L["c_left"] + L["c_size"] + L["c_gap"], cy, L["c_size"], L["c_cb_h"])
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_SEQ, 0, 1), "dissimilarity rank / number of pairs", ticks=[0, 1],
            orientation="horizontal")
    F.nk("c", "group-mean H1 RDM (drawn, 2016 values)", {"n_pairs": int(len(grp)), "min": float(np.min(grp)),
         "max": float(np.max(grp))}, GRDM, "group_mean_H1_rdm_grad_crossnobis",
         derivation=f"per listener mean of olc__grad__rdm_crossnobis over H1 windows, then mean over the {N} listeners")
    F.panel("c", family="M", plotted="RDMs over the 64 target words, each shown as the rank of each pair's dissimilarity "
            "divided by the number of pairs (diagonal blank). Facet 1: group-mean gradiometer crossnobis RDM averaged over "
            "the H1 windows (per listener, then over listeners); facets 2-3: the frozen A1 and B1 model RDMs.",
            ordering="words grouped by manner class (token_table.json 'manner'; classes alphabetical, words by condition "
                     f"index within a class); white lines = class boundaries; classes with fewer than {L['min_grp_label']} "
                     "words unlabelled (as v3 1c)", N=N, h1_windows=h1, values_file=FL.rel(RDMV),
            checks={"E9_H1_mean_equals_C2C6": rv["check_E9_equals_C2C6_sensor_rdm_grad_crossnobis_H1mean_maxabsdiff"],
                    "models_equal_C2C6": rv["check_models_A1_B1_equal_C2C6"]})


def main():
    F = FL.Fig4(STEM, __file__, {"a": "S", "b": "L", "c": "M", "d": "A"})
    dv = F.json(DV)
    S = dv["winner"]
    ex = F.npz(P1 / f"C2C6_example_{S}.npz")
    exprov = json.loads(str(ex["provenance_json"]))
    cv = F.json(CURVES)
    rv = F.json(RDMV)
    gs = F.json(GS)
    tok = F.json(TOKENS)
    mz = F.npz(MODELS)
    grp = np.asarray(F.npz(GRDM)["group_mean_H1_rdm_grad_crossnobis"], float)
    crop, meta = v2_crop(F)
    fig = FL.figure(W, H)
    panel_a(fig, F, crop, meta)
    panel_b(fig, F, ex, exprov, dv, cv, gs)
    panel_c(fig, F, grp, mz, tok, gs, rv)
    res = FL.place_map(fig, F, "Fig1d", *BOX["d"][:2])
    F.panel("d", family="A", executor="EXEC-FIG", package="$F/maps/Fig1d", composed=res is not None)
    for k, b in BOX.items():
        FL.letter4(fig, b[0], b[1], k)
    F.facts["boxes_mm"] = BOX
    F.facts["letter_zone_violations"] = FL.zone_check(fig, BOX)
    F.save(fig)


if __name__ == "__main__":
    main()
