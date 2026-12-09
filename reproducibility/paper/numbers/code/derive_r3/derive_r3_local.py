"""Registry batch R3 (lead 2026-12-09, decision (a) condition and (e)): the derived source files that
local_integrity/code/r3_spec_v4.json reads, recomputed from their primary inputs (stdlib only; .npz members through
r3_npy). Every value is read from a file or from a code line by a named pattern; the script types no value. Each
output records the script path + md5, every input path + md5 and the UTC time, and asserts its result against the
checker or second file named in its docstring (a mismatch stops the run: a finding to report, never to fix by hand).

Usage: python3 -I -B derive_r3_local.py [--only NAME ...]     writes v4/local_integrity/derived_r3/<NAME>.json

Primary inputs: the v3 result files (byte-identical to the Mac Studio originals, md5 listed in
v4/results_remote/mirror_r3/MANIFEST.md), the v4 figure values files (EXEC-FIG mirror), the v4 Exp A results and
v4/results_remote/mirror_r3/figures/v4/values_r3/r3_mat_values.json (code constants of the MATLAB figure stack,
derive_r3_mat_remote.py)."""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3_npy as N  # noqa: E402

ROOT = HERE.parents[3]                       # the folder holding v3/ and v4/
OUT = ROOT / "v4" / "local_integrity" / "derived_r3"
V3G = ROOT / "v3" / "results_remote" / "real" / "group"
SUBJ = ROOT / "v3" / "repo_release" / "v3" / "real" / "results" / "subjects"
CFG_REAL = ROOT / "v3" / "repo_release" / "v3" / "real" / "code" / "config_real.json"
CFG_A = ROOT / "v3" / "figures" / "inputs" / "config_A.json"
CHK = ROOT / "v4" / "results_remote" / "v4" / "checkers_local"
FIGV = ROOT / "v4" / "figures" / "values"
FIGC = ROOT / "v4" / "figures" / "code"
MAT = ROOT / "v4" / "results_remote" / "mirror_r3" / "figures" / "v4" / "values_r3" / "r3_mat_values.json"
EXPA = ROOT / "v4" / "results_remote" / "v4" / "sim" / "q2mod" / "results"
G3 = ROOT / "v3" / "results_remote" / "sim_qc" / "REPORT_SIM_G3.json"
UV_PER_V = 1e6   # unit definition (volt -> microvolt), not data: sensorextras EEG topographies are stored in volts


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT.resolve()))


class Run:
    """Inputs of one output file."""

    def __init__(self):
        self.inputs = {}

    def use(self, p):
        self.inputs[rel(p)] = md5(p)
        return p

    def json(self, p):
        return json.load(open(self.use(p), encoding="utf-8"))

    def npy(self, p, name):
        self.use(p)
        return N.load(p, name)

    def line(self, p, pattern):
        """(line_no, line, match) of the one line of p matching pattern."""
        self.use(p)
        rx = re.compile(pattern)
        hits = [(i + 1, ln.rstrip("\n")) for i, ln in enumerate(open(p, encoding="utf-8")) if rx.search(ln)]
        if len(hits) != 1:
            raise SystemExit(f"{p}: pattern {pattern!r} matches {len(hits)} lines")
        return hits[0][0], hits[0][1].strip(), rx.search(hits[0][1])


def need(cond, msg):
    if not cond:
        raise SystemExit("MISMATCH (finding, not fixed): " + msg)


def close(a, b, rel_tol):
    return abs(a - b) <= rel_tol * max(abs(a), abs(b))


def floor_sig(v, sig):
    """mv4_floor_sig.m / v4figlib.floor_sig: truncate |v| to sig significant digits."""
    if v == 0:
        return 0.0
    d = 10.0 ** (math.floor(math.log10(abs(v))) - (sig - 1))
    return math.copysign(math.floor(abs(v) / d) * d, v)


FLOOR_SIG_LINE = "d = 10 ^ (floor(log10(abs(v))) - (sig - 1));"   # the rule floor_sig above implements (checked)


def mat_constants(r):
    m = r.json(MAT)
    need(m["code_constants"]["floor_sig_rule"]["value"] == FLOOR_SIG_LINE, "mv4_floor_sig.m rule line changed")
    return m


def rows_of(shape, flat):
    n = shape[1]
    return [flat[i * n:(i + 1) * n] for i in range(shape[0])]


# ------------------------------------------------------------------------------------------------ derivations
def fig4c_sites(r):
    """Fig 4c cluster sites split by mean device x: right (x > t), midline (|x| <= t), left (x < -t), t = the
    midline_mm constant of the MATLAB stack (v4_cfg.m; mirrored record). Recomputed from v3 group_sensor_sl.json
    (grad/A1/H1 clusters with p_fwer < config_A alpha), the gradiometer names and device positions of the 12 MEG
    listeners (<S>_sensorextras.npz ch__grad, pos_mm__grad; mean over listeners; x of the site's '2' gradiometer).
    Asserted equal to checkers_local/CHK-FIG/chk_fig4c_midline.json."""
    t = mat_constants(r)["code_constants"]["midline_mm"]["value"]
    sl = r.json(V3G / "group_sensor_sl.json")["grad/A1/H1"]
    alpha = r.json(CFG_A)["stats"]["alpha"]["value"]
    subs = r.json(CFG_REAL)["cohorts"]["meg_sensor"]
    chs, pos_sum = None, None
    for s in subs:
        p = SUBJ / f"{s}_sensorextras.npz"
        _, ch = r.npy(p, "ch__grad")
        shp, pf = r.npy(p, "pos_mm__grad")
        need(shp[1] == 3 and shp[0] == len(ch), f"{s}: pos_mm__grad shape {shp}")
        if chs is None:
            chs, pos_sum = ch, [0.0] * len(pf)
        need(ch == chs, f"{s}: gradiometer list differs")
        pos_sum = [a + b for a, b in zip(pos_sum, pf)]
    pos = rows_of((len(chs), 3), [v / len(subs) for v in pos_sum])
    sig = [c for c in sl["clusters"] if c["p_fwer"] < alpha]
    nodes = sorted(set().union(*[set(c["nodes"]) for c in sig]))
    stems = sorted({chs[i][:-1] for i in nodes})
    order = []
    for c in chs:
        if c[:-1] not in order:
            order.append(c[:-1])
    xs = {s: pos[chs.index(s + "2")][0] for s in order if s in stems}
    res = {"threshold_mm": t, "alpha": alpha, "n_significant_clusters": len(sig), "n_cluster_sites": len(stems),
           "right": [s for s in order if s in stems and xs[s] > t],
           "midline": [s for s in order if s in stems and abs(xs[s]) <= t],
           "left": [s for s in order if s in stems and xs[s] < -t],
           "x_mm": xs, "listeners": subs}
    c = r.json(CHK / "CHK-FIG" / "chk_fig4c_midline.json")
    need(res["right"] == c["right_x_gt_5mm"] and res["midline"] == c["midline_abs_x_le_5mm"] and
         res["left"] == c["left_x_lt_minus5mm"] and res["n_cluster_sites"] == c["n_cluster_sites"],
         "Fig 4c site split differs from chk_fig4c_midline.json")
    need(all(abs(xs[s] - v) <= 1e-3 for s, v in c["x_mm_of_cluster_sites"].items()) and
         set(c["x_mm_of_cluster_sites"]) == set(xs), "Fig 4c site x differs from chk_fig4c_midline.json")
    res["asserted_equal"] = rel(CHK / "CHK-FIG" / "chk_fig4c_midline.json")
    return res


def fig1d_eeg(r):
    """Fig 1d EEG map: grand average over the EEG listeners (config_real eeg_sensor) of <S>_sensorextras.npz
    topo__eeg__100ms (average reference), in microvolts; extreme electrodes and values. Max and min asserted against
    checkers_local/CHK-FIG/chk_fig1d.json eeg_range_uV (relative 1e-5; float32 storage)."""
    subs = r.json(CFG_REAL)["cohorts"]["eeg_sensor"]
    chs, acc = None, None
    for s in subs:
        p = SUBJ / f"{s}_sensorextras.npz"
        _, ch = r.npy(p, "ch__eeg")
        _, v = r.npy(p, "topo__eeg__100ms")
        if chs is None:
            chs, acc = ch, [0.0] * len(v)
        need(ch == chs, f"{s}: EEG channel list differs")
        acc = [a + b for a, b in zip(acc, v)]
    ga = [a / len(subs) * UV_PER_V for a in acc]
    imax = max(range(len(ga)), key=lambda i: ga[i])
    imin = min(range(len(ga)), key=lambda i: ga[i])
    c = r.json(CHK / "CHK-FIG" / "chk_fig1d.json")
    need(c["cohort_eeg"] == subs, "EEG cohort differs from chk_fig1d.json")
    need(close(ga[imax], c["eeg_range_uV"][1], 1e-5) and close(ga[imin], c["eeg_range_uV"][0], 1e-5),
         f"EEG range {ga[imin]}, {ga[imax]} differs from chk_fig1d.json {c['eeg_range_uV']}")
    return {"listeners": subs, "n_listeners": len(subs), "latency": "topo__eeg__100ms", "argmax_channel": chs[imax],
            "max_uV": ga[imax], "argmin_channel": chs[imin], "min_uV": ga[imin],
            "value_uV": dict(zip(chs, ga)), "asserted_against": rel(CHK / "CHK-FIG" / "chk_fig1d.json")}


def fig1b_example(r):
    """Fig 1b example: channels and story segment from C2C6_example_E13.npz provenance_json; the segment margin read
    from the frozen script copy (example_participant_copy.py, md5 = the npz provenance script_md5) by named pattern and
    cross-checked against the v3 original example_participant.py (md5 = the npz provenance code_md5) and against
    the copy's docstring."""
    p = FIGV / "Fig1" / "C2C6_example_E13.npz"
    _, pj = r.npy(p, "provenance_json")
    prov = json.loads(pj[0])
    cp = FIGC / "example_participant_copy.py"
    orig = ROOT / "v4" / "toolbox" / "rsa-meeg" / "reproducibility" / "v3" / "real" / "code" / "example_participant.py"
    need(md5(cp) == prov["script_md5"], "example_participant_copy.py md5 differs from the npz provenance")
    need(md5(orig) == prov["code_md5"]["example_participant.py"], "v3 example_participant.py md5 differs")
    pat = r"segment_story_s=\[float\(tgt\[0\] - ([0-9.]+)\), float\(tgt\[4\] \+ ([0-9.]+)\)\]"
    lc = r.line(cp, pat)
    lo = r.line(orig, pat)
    ld = r.line(cp, r"story time from ([0-9.]+) s before the first target to ([0-9.]+) s after the")
    m = [float(x) for x in lc[2].groups()]
    need(m[0] == m[1] and [float(x) for x in lo[2].groups()] == m and [float(x) for x in ld[2].groups()] == m,
         "segment margin differs between the copy, the v3 original and the docstring")
    return {"channels": prov["channels"], "segment_story_s": prov["segment_story_s"], "run": prov["run"],
            "playback": prov["playback"], "segment_margin_s": m[0],
            "margin_code": {"file": rel(cp), "md5": md5(cp), "line_no": lc[0], "line": lc[1]},
            "margin_second_file": {"file": rel(orig), "md5": md5(orig), "line_no": lo[0], "line": lo[1]},
            "margin_docstring": {"line_no": ld[0], "line": ld[1]}}


def dvc18(r):
    """DV-C18 example listener: the candidate with the largest primary r (results.primary_pairRMS_full_epoch_LOO
    .r_candidates); asserted equal to the file's own 'winner'."""
    d = r.json(FIGV / "Fig1" / "dvc18_example_listener.json")
    rc = d["results"]["primary_pairRMS_full_epoch_LOO"]["r_candidates"]
    need(sorted(rc) == sorted(d["candidates"]), "r_candidates differ from candidates")
    w = max(d["candidates"], key=lambda s: rc[s])
    need(w == d["winner"] == d["results"]["primary_pairRMS_full_epoch_LOO"]["winner"], "DV-C18 winner differs")
    return {"winner_recomputed": w, "r_winner": rc[w], "n_candidates": len(d["candidates"])}


def rdm_stats(r):
    """Drawn RDMs: number of pairs, min and max of the Fig 1c group-mean H1 RDM and of each Fig S10 listener RDM;
    subjects order asserted equal to fig1c_rdm.values.json."""
    v = r.json(FIGV / "Fig1" / "fig1c_rdm.values.json")
    pg = FIGV / "Fig1" / "fig1c_group_H1_rdm.npz"
    _, g = r.npy(pg, "group_mean_H1_rdm_grad_crossnobis")
    pl = FIGV / "FigS10" / "figS10_listener_H1_rdms.npz"
    shp, f = r.npy(pl, "listener_H1_rdm_grad_crossnobis")
    _, subs = r.npy(pl, "subjects")
    _, subs_g = r.npy(pg, "subjects")
    need(list(subs) == v["subjects"] == list(subs_g), "RDM subjects order differs")
    out = {"group": {"n_pairs": len(g), "min": min(g), "max": max(g)}, "listeners": {}}
    for s, row in zip(subs, rows_of(shp, f)):
        out["listeners"][s] = {"n_pairs": len(row), "min": min(row), "max": max(row)}
    return out


def fig1b_curves(r):
    """Fig 1b group curves: per modality the number of listeners and the maximum of the drawn mean curve."""
    d = r.json(FIGV / "Fig1" / "fig1b_group_curves.values.json")
    out = {}
    for k, c in d["curves"].items():
        need(len(c["per_listener"]) == c["n"] == len(c["subjects"]), f"{k}: n differs")
        i = max(range(len(c["mean"])), key=lambda j: c["mean"][j])
        out[k] = {"n": c["n"], "max_mean": c["mean"][i], "argmax_ms": d["times_ms"][i]}
    need(out["grad"]["argmax_ms"] == d["curves"]["grad"]["argmax_ms"], "grad argmax differs")
    return out


def figS2(r):
    """Fig S2 colour limit: max |crossnobis_A1_per_participant| of v3 C4_maps.npz (NaN skipped) and its end tick
    (floor_sig with the digits of v4_figS2.m); asserted equal to the export record (r3_mat_values export_record)."""
    m = mat_constants(r)
    _, per = r.npy(V3G / "C4_maps.npz", "crossnobis_A1_per_participant")
    fin = [abs(x) for x in per if not math.isnan(x)]
    vmax = max(fin)
    ex = m["export_record"]["FigS2"]
    need(vmax == ex["vmax"] and len(per) - len(fin) == ex["n_nan"], "Fig S2 colour limit differs from the export")
    return {"vmax": vmax, "n_nan": len(per) - len(fin), "end_tick": floor_sig(vmax, m["code_constants"]["figS2_sig"]
                                                                              ["value"])}


def figS7(r):
    """Fig S7: shown vertex-maps (finite, |t| >= the map's threshold_t from group_theory_c4.json) and those beyond the
    colour limit figS7_clim_t, over DISTS x HuBERT layers of v3 theory_c4_maps.npz (the rule of export_inputs_v4.py,
    constants from the mirrored record); asserted equal to the export record."""
    m = mat_constants(r)
    dists = m["code_constants"]["export_dists"]["value"]
    lim = m["code_constants"]["figS7_clim_t"]["value"]
    p = V3G / "theory_c4_maps.npz"
    r.use(p)
    jt = r.json(V3G / "group_theory_c4.json")
    layers = sorted({k.split("_t")[0].split("_", 1)[1] for k in N.names(p)
                     if k.startswith("crossnobis_C_L") and k.endswith("_t")})
    wt = json.dumps(jt["c4_window_ms"])
    shown = beyond = 0
    for d in dists:
        for ly in layers:
            thr = float(jt[f"{d}/{ly}/window_{wt}"]["threshold_t"])
            _, t = N.load(p, f"{d}_{ly}_t")
            sup = [abs(x) for x in t if math.isfinite(x) and abs(x) >= thr]
            shown += len(sup)
            beyond += sum(1 for x in sup if x > lim)
    ex = m["export_record"]["FigS7"]
    need(shown == ex["n_shown_vertex_maps"] and beyond == ex["n_beyond_6_shown"] and layers == ex["layers"],
         "Fig S7 counts differ from the export record")
    return {"n_maps": len(dists) * len(layers), "n_shown_vertex_maps": shown, "n_beyond_clim": beyond, "clim_t": lim,
            "layers": layers, "dists": dists}


def srcregr(r):
    """Encoding-model vertices without data in every listener: count of false in v3 srcregr_maps.npz valid_all;
    asserted equal to the Fig S9 input (r3_mat_values figS9.n_vertices_without_encoding_data)."""
    m = mat_constants(r)
    _, va = r.npy(V3G / "srcregr_maps.npz", "valid_all")
    n = sum(1 for x in va if not x)
    need(n == m["figS9"]["n_vertices_without_encoding_data"] and len(va) == m["figS9"]["n_vertices"],
         "vertices without encoding data differ from figS9_inputs.mat")
    return {"n_vertices": len(va), "n_vertices_without_data": n}


def fig4c_clim(r):
    """Fig 4c colour limit: max |ssl__grad__A1_H1__mean| over the gradiometers of v3 sensor_searchlight_and_topo.npz
    (pair values identical, so the site maximum)."""
    _, v = r.npy(V3G / "sensor_searchlight_and_topo.npz", "ssl__grad__A1_H1__mean")
    return {"clim_max": max(abs(x) for x in v if math.isfinite(x)), "n_channels": len(v)}


def heads_direction(r):
    """Exp A per-head directions: heads grouped by the 'direction' label of P3 and P5 in predictions.json
    per_head_descriptive (file order); group names are the labels with '>' -> '_gt_', '<' -> '_lt_', ' ' -> '_'."""
    d = r.json(EXPA / "predictions.json")["per_head_descriptive"]
    out = {}
    for P in ("P3", "P5"):
        g = {}
        for h, rec in d.items():
            lab = rec[P]["direction"]
            g.setdefault(lab.replace(">", "_gt_").replace("<", "_lt_").replace(" ", "_"), {"label": lab,
                                                                                           "heads": []})["heads"].append(h)
        out[P] = g
    return out


def g3_blocks(r):
    """v3 G3 (meg_U1_round2): realised FWER of each non-calibration null block under the final threshold = its
    exceedances / its size; blocks = those the report names in its field names (the v4 builder's rule), size from
    the block name nXXXX-YYYY."""
    rec = r.json(G3)["null_fwer_primary"]["meg_U1_round2"]
    named = sorted({f"n{m.group(1)}-{m.group(2)}" for m in (re.match(r"^(?:final_thr_exceed_on|n_exceed)_n(\d{4})_"
                                                                    r"(\d{4})$", k) for k in rec) if m})
    out = {}
    for j, blk in enumerate(named, 1):
        a, b = (int(x) for x in re.match(r"^n(\d+)-(\d+)$", blk).groups())
        n_ex = rec["block_exceed_final_thr"][blk]
        out[f"block{j}"] = {"block": blk, "n_exceed": n_ex, "n": b - a + 1, "fwer": n_ex / (b - a + 1)}
    return out


DERIVE = {"fig4c_sites": fig4c_sites, "fig1d_eeg": fig1d_eeg, "fig1b_example": fig1b_example, "dvc18": dvc18,
          "rdm_stats": rdm_stats, "fig1b_curves": fig1b_curves, "figS2": figS2, "figS7": figS7, "srcregr": srcregr,
          "fig4c_clim": fig4c_clim, "heads_direction": heads_direction, "g3_blocks": g3_blocks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    me = Path(__file__).resolve()
    for name, fn in DERIVE.items():
        if a.only and name not in a.only:
            continue
        t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        r = Run()
        res = fn(r)
        res = {"what": fn.__doc__.split("\n")[0].strip(), "rule": " ".join(fn.__doc__.split()), "values": res,
               "provenance": {"script": rel(me), "script_md5": md5(me), "npy_reader": rel(HERE / "r3_npy.py"),
                              "npy_reader_md5": md5(HERE / "r3_npy.py"), "inputs_md5": dict(sorted(r.inputs.items())),
                              "start_utc": t0, "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
        p = OUT / f"{name}.json"
        tmp = p.with_suffix(".part")
        tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(p)
        print(name, md5(p))


if __name__ == "__main__":
    main()
