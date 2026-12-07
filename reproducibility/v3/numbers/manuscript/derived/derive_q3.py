"""derive_q3.py -- derived numbers for the v3 Q3 text (W-E, 2026-12-05).

Writes v3/manuscript/derived/q3_derived.json. Every key under "values" holds
  value    one number (int for counts),
  op       copy | count | min | max | arith | order_statistic | index,
  formula  plain-text rule,
  sources  list of {file (relative to v3/), json_path (list of keys; list indices as strings)}.

Why a derived file exists at all:
  (a) values that are not stored as one JSON leaf (ranges, counts, ratios, p x n_signs numerators);
  (b) "copy" values: single leaves whose JSON key itself contains '/', e.g.
      group_sensor.json -> hypotheses -> "H1/olc/crossnobis" -> mean. The token path syntax of
      v3_numbers.py splits on '/', so such leaves cannot be addressed by a token; the copy keeps the
      exact float and records the unambiguous key list.
Rules: reads only v3 result files under v3/results_remote/real/; arithmetic, counting, min/max and
sorting only; no new statistics or tests; no typed-in result numbers (the only constants are the
commented thresholds below). "checks" records the qualitative claims of the Q3 text that rest on
these values (order, uniqueness, sign); the script exits 1 if one fails.

Usage: python3 derive_q3.py [--out PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/jingmin/Downloads/rsa_v2_experiments/v3/local_integrity/code")
import _common as C  # noqa: E402  (W-A helpers: Provenance, md5, dump_json; imported, never edited)

V3 = C.ROOT / "v3"
OUT = V3 / "manuscript" / "derived" / "q3_derived.json"

GS = "results_remote/real/group/group_sensor.json"
GT = "results_remote/real/group/group_theory_models.json"
GSRC = "results_remote/real/group/group_source.json"
GC4 = "results_remote/real/group/group_c4.json"
GTC4 = "results_remote/real/group/group_theory_c4.json"
GREG = "results_remote/real/group/group_srcregr.json"
GF3 = "results_remote/real/group/group_fig3b.json"
RHO = "results_remote/real/models/d8/model_rho_matrix.json"
TT = "results_remote/real/models/token_table.json"
PLAN1 = "results_remote/real/models/analysis_plan_v1.json"
PRES = "results_remote/real/qc/dvc13_diag_presence.json"

# --- thresholds and conventions (analysis parameters from the plan, not results) -------------------
ALPHA_CLUSTER = 0.05  # two-sided cluster-mass tests (time courses, ROIs, searchlights): a cluster counts as a
#                       correspondence when its FWER p < .05 (spec 4.4; config_A stats/alpha)
ONSET_MS = 0  # word onset. A "pre-onset cluster" is a significant cluster whose last window is centred at or
#               before onset, i.e. it ends by +half a window (R3-FRAMING: "ended by +25 ms")
LAG_DECIMALS = 6  # next-word lags (MFA times on a 10-ms grid) are rounded to 1e-6 ms before comparisons,
#                   to remove float noise from onset subtraction (13.23 - 13.07 = 0.16000000000000014)
MS_PER_S = 1000  # unit conversion


class Deriver:
    def __init__(self, script):
        self.prov = C.Provenance(script)
        self.cache = {}
        self.vals = {}
        self.checks = []

    def load(self, rel):
        if rel not in self.cache:
            p = V3 / rel
            self.prov.add_input(p)
            with open(p) as f:
                self.cache[rel] = json.load(f)
        return self.cache[rel]

    def get(self, rel, *keys):
        o = self.load(rel)
        for k in keys:
            o = o[int(k)] if isinstance(o, list) else o[k]
        return o

    @staticmethod
    def src(rel, *keys):
        return {"file": rel, "json_path": [str(k) for k in keys]}

    def put(self, name, value, op, formula, sources, label=None):
        if name in self.vals:
            raise KeyError(f"duplicate derived key {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}: value {value!r} is not a number")
        e = {"value": value, "op": op, "formula": formula, "sources": sources}
        if label is not None:
            e["label"] = label
        self.vals[name] = e
        return value

    def copy(self, name, rel, *keys, label=None):
        v = self.get(rel, *keys)
        return self.put(name, v, "copy",
                        "copied leaf; the JSON key path contains '/' inside a key, which the token path "
                        "syntax cannot address", [self.src(rel, *keys)], label)

    def check(self, claim, ok, detail=""):
        self.checks.append({"claim": claim, "pass": bool(ok), "detail": str(detail)})

    def check_quiet(self, ok):
        """accumulate a per-item condition; quiet_ok() reports (and resets) whether all held."""
        self._quiet = getattr(self, "_quiet", True) and bool(ok)

    def quiet_ok(self):
        ok, self._quiet = getattr(self, "_quiet", True), True
        return ok


def as_count(x):
    """p x n_signs and similar products must be integral (exact sign-flip p = k / 2^N)."""
    r = round(x)
    if abs(x - r) > 1e-9:
        raise ValueError(f"{x!r} is not integral")
    return int(r)


def sig(clusters):
    return [c for c in clusters if c["p_fwer"] < ALPHA_CLUSTER]


def overlaps(c, w0, w1):
    """cluster c (start_ms, end_ms) shares time with [w0, w1]."""
    return c["start_ms"] < w1 and w0 < c["end_ms"]


def derive(d):
    W = d.get(GS, "windows")
    T_MEG = ("time_courses_meg",)

    # ---------------- design constants -------------------------------------------------------------
    d.put("win_width_ms", W[0][1] - W[0][0], "arith", "windows[0] end - start (analysis window width)",
          [d.src(GS, "windows", 0)])
    d.put("win_step_ms", W[1][0] - W[0][0], "arith", "windows[1] start - windows[0] start (window step)",
          [d.src(GS, "windows", 0), d.src(GS, "windows", 1)])
    d.put("win_span_start_ms", W[0][0], "index", "start of the first analysis window",
          [d.src(GS, "windows", 0, 0)])
    d.put("win_span_end_ms", W[-1][1], "index", "end of the last analysis window",
          [d.src(GS, "windows", len(W) - 1, 1)])
    EPOCH_WHY = ("no v3 result JSON holds the epoch bounds (epochs_v3.py; DESIGN_REAL.md gives the analysis epoch as "
                 "-0.2...0.6 s); nearest field of the same pipeline: the analysis-window grid of group_sensor.json, "
                 "which tiles the epoch exactly")
    d.put("epoch_start_ms", W[0][0], "index", "epoch start = start of the first analysis window; " + EPOCH_WHY,
          [d.src(GS, "windows", 0, 0)])
    d.put("epoch_end_ms", W[-1][1], "index", "epoch end = end of the last analysis window; " + EPOCH_WHY,
          [d.src(GS, "windows", len(W) - 1, 1)])
    d.put("n_windows", len(W), "count", "number of analysis windows", [d.src(GS, "windows")])
    h1w = d.get(GS, "H1_windows")
    h2w = d.get(GS, "H2_windows")

    # ---------------- H1 / H2 (hypotheses) ---------------------------------------------------------
    H = ("hypotheses",)
    for tag, key in (("h1", "H1/olc/crossnobis"), ("h1_unc", "H1/unc/crossnobis"), ("h1_corr", "H1/olc/correlation"),
                     ("h2", "H2/olc/crossnobis"), ("h2_corr", "H2/olc/correlation")):
        e = d.get(GS, *H, key)
        d.copy(f"{tag}_mean", GS, *H, key, "mean")
        d.copy(f"{tag}_p", GS, *H, key, "p_one_sided")
        d.put(f"{tag}_p_count", as_count(e["p_one_sided"] * e["n_signs"]), "arith",
              "p_one_sided x n_signs (numerator of the exact sign-flip p = k / n_signs)",
              [d.src(GS, *H, key, "p_one_sided"), d.src(GS, *H, key, "n_signs")])
        d.put(f"{tag}_npos", sum(x > 0 for x in e["per_subject"]), "count",
              "number of participants with per_subject value > 0", [d.src(GS, *H, key, "per_subject")])
        d.copy(f"{tag}_n", GS, *H, key, "n")
    d.copy("n_signs_sensor", GS, *H, "H1/olc/crossnobis", "n_signs")
    hns = {d.get(GS, *H, k_, "n_signs") for k_ in ("H1/olc/crossnobis", "H1/unc/crossnobis", "H1/olc/correlation",
                                                   "H2/olc/crossnobis", "H2/olc/correlation")}
    d.check("Table 1 / R-Q3.2: every H1/H2 window test has the same n_signs as H1/olc/crossnobis", len(hns) == 1, hns)
    d.put("h1_olc_unc_p_count_max", max(d.vals["h1_p_count"]["value"], d.vals["h1_unc_p_count"]["value"]), "max",
          "max of the H1 p numerators with and without overlap correction ('both p = k / n_signs')",
          [d.src(GS, *H, "H1/olc/crossnobis", "p_one_sided"), d.src(GS, *H, "H1/unc/crossnobis", "p_one_sided"),
           d.src(GS, *H, "H1/olc/crossnobis", "n_signs")])
    hp = [d.get(GS, *H, k_, "p_one_sided") for k_ in ("H1/olc/crossnobis", "H1/unc/crossnobis")]
    d.put("h1_olc_unc_max_p", max(hp), "max", "max of the H1 one-sided p with and without overlap correction",
          [d.src(GS, *H, "H1/olc/crossnobis", "p_one_sided"), d.src(GS, *H, "H1/unc/crossnobis", "p_one_sided")])
    d.check("H1 p equal with and without overlap correction ('both p = ...')", hp[0] == hp[1], hp)
    d.copy("h1_block_p", GS, *H, "H1/olc/crossnobis/block_permutation", "p_one_sided")
    d.copy("h1_block_nperm", GS, *H, "H1/olc/crossnobis/block_permutation", "n_perm")
    d.check("H1 significant at its alpha", d.get(GS, *H, "H1/olc/crossnobis", "significant") is True)
    d.check("H2 (crossnobis) not significant at its alpha",
            d.get(GS, *H, "H2/olc/crossnobis", "significant") is False)

    # ---------------- A1 sensor clusters (R-Q3.1 item 2) -------------------------------------------
    nsig = d.vals["n_signs_sensor"]["value"]
    tc = lambda k: d.get(GS, *T_MEG, k)  # noqa: E731
    a1g = "olc/grad/prho_crossnobis_A1"
    s = sig(tc(a1g)["clusters"])
    d.check("A1 grad crossnobis: exactly one significant cluster, positive", len(s) == 1 and s[0]["sign"] == "positive",
            [(c["start_ms"], c["end_ms"], c["p_fwer"]) for c in s])
    i0 = tc(a1g)["clusters"].index(s[0])
    c0 = s[0]
    d.put("a1_grad_cn_nsig", len(s), "count", "clusters with p_fwer < .05", [d.src(GS, *T_MEG, a1g, "clusters")])
    d.copy("a1_grad_cn_start", GS, *T_MEG, a1g, "clusters", i0, "start_ms")
    d.copy("a1_grad_cn_end", GS, *T_MEG, a1g, "clusters", i0, "end_ms")
    d.copy("a1_grad_cn_p", GS, *T_MEG, a1g, "clusters", i0, "p_fwer")
    d.put("a1_grad_cn_p_count", as_count(c0["p_fwer"] * tc(a1g)["n_signs"]), "arith",
          "cluster p_fwer x n_signs", [d.src(GS, *T_MEG, a1g, "clusters", i0, "p_fwer"), d.src(GS, *T_MEG, a1g, "n_signs")])
    tt = tc(a1g)["t"]
    wins = range(c0["start_win"], c0["end_win"] + 1)
    kpk = max(wins, key=lambda i: tt[i])
    d.put("a1_grad_cn_peak_t", tt[kpk], "max", "max of t over the cluster's windows (start_win..end_win)",
          [d.src(GS, *T_MEG, a1g, "t"), d.src(GS, *T_MEG, a1g, "clusters", i0)])
    d.put("a1_grad_cn_peak_win_start", W[kpk][0], "index", "start of the window holding the peak t",
          [d.src(GS, "windows", kpk, 0)])
    d.put("a1_grad_cn_peak_win_end", W[kpk][1], "index", "end of the window holding the peak t",
          [d.src(GS, "windows", kpk, 1)])

    def overlap_cluster(name, rel, sec, key, ref, nsk="n_signs"):
        """the unique significant cluster of sec/key that overlaps the time span ref=(w0, w1)."""
        cl = d.get(rel, *sec, key)["clusters"]
        hit = [i for i, c in enumerate(cl) if c["p_fwer"] < ALPHA_CLUSTER and overlaps(c, *ref)]
        d.check(f"{name}: exactly one significant cluster overlapping {ref[0]}..{ref[1]} ms", len(hit) == 1,
                [(cl[i]["sign"], cl[i]["start_ms"], cl[i]["end_ms"]) for i in hit])
        i = hit[0]
        d.copy(f"{name}_start", rel, *sec, key, "clusters", i, "start_ms")
        d.copy(f"{name}_end", rel, *sec, key, "clusters", i, "end_ms")
        d.copy(f"{name}_p", rel, *sec, key, "clusters", i, "p_fwer")
        d.put(f"{name}_p_count", as_count(cl[i]["p_fwer"] * d.get(rel, *sec, key)[nsk]), "arith",
              "cluster p_fwer x n_signs", [d.src(rel, *sec, key, "clusters", i, "p_fwer"), d.src(rel, *sec, key, nsk)])
        return cl[i]

    a1span = (c0["start_ms"], c0["end_ms"])
    overlap_cluster("a1_mag_cn", GS, T_MEG, "olc/mag/prho_crossnobis_A1", a1span)
    overlap_cluster("a1_grad_corr", GS, T_MEG, "olc/grad/prho_correlation_A1", a1span)

    # ---------------- noise ceiling (caption; R-Q3.1 item 8) ---------------------------------------
    NC = ("noise_ceiling", "olc/grad/crossnobis")
    lo, up = d.get(GS, *NC, "lower"), d.get(GS, *NC, "upper")
    d.copy("nc_lower_first", GS, *NC, "lower", 0)
    for nm, arr in (("lower", lo), ("upper", up)):
        d.put(f"nc_{nm}_min", min(arr), "min", f"min of noise-ceiling {nm} bound over all windows", [d.src(GS, *NC, nm)])
        d.put(f"nc_{nm}_max", max(arr), "max", f"max of noise-ceiling {nm} bound over all windows", [d.src(GS, *NC, nm)])
        d.put(f"nc_{nm}_h1_min", min(arr[i] for i in h1w), "min", f"min of {nm} bound over the H1 windows",
              [d.src(GS, *NC, nm), d.src(GS, "H1_windows")])
        d.put(f"nc_{nm}_h1_max", max(arr[i] for i in h1w), "max", f"max of {nm} bound over the H1 windows",
              [d.src(GS, *NC, nm), d.src(GS, "H1_windows")])

    # ---------------- A2 (R-Q3.1 item 8) -----------------------------------------------------------
    a2g = "olc/grad/prho_crossnobis_A2"
    s = sig(tc(a2g)["clusters"])
    d.put("a2_grad_cn_nsig", len(s), "count", "clusters with p_fwer < .05", [d.src(GS, *T_MEG, a2g, "clusters")])
    d.put("a2_grad_cn_start_min", min(c["start_ms"] for c in s), "min", "earliest start over the significant clusters",
          [d.src(GS, *T_MEG, a2g, "clusters")])
    d.put("a2_grad_cn_end_max", max(c["end_ms"] for c in s), "max", "latest end over the significant clusters",
          [d.src(GS, *T_MEG, a2g, "clusters")])
    d.check("A2 grad crossnobis: every significant cluster positive", all(c["sign"] == "positive" for c in s))

    # ---------------- repetition curve (R-Q3.1 item 5) ---------------------------------------------
    RC = ("repetition_curve",)
    kused = d.get(GS, *RC, "k_used_per_subject")
    ks = sorted({k for v in kused.values() for k in v if k > 0})
    d.check("repetition curve has three k levels", len(ks) == 3, ks)
    d.put("rep_k_lo", ks[0], "order_statistic", "smallest k > 0 in k_used_per_subject",
          [d.src(GS, *RC, "k_used_per_subject")])
    d.put("rep_k_mid", ks[1], "order_statistic", "second-smallest k > 0 in k_used_per_subject",
          [d.src(GS, *RC, "k_used_per_subject")])
    alpha_h = d.get(PLAN1, "alpha")  # pre-specified per-hypothesis alpha (Bonferroni over H1, H2)
    for k, tag in ((ks[0], "lo"), (ks[1], "mid"), (ks[2], "all")):
        key = f"H1/k{k}"
        e = d.get(GS, *RC, key)
        d.copy(f"rep_h1_{tag}_mean", GS, *RC, key, "mean_effect")
        d.copy(f"rep_h1_{tag}_n", GS, *RC, key, "n")
        npass = sum(p <= alpha_h for p in e["p_per_draw"])
        d.put(f"rep_h1_{tag}_npass", npass, "count", "draws with p <= alpha (analysis_plan_v1 alpha)",
              [d.src(GS, *RC, key, "p_per_draw"), d.src(PLAN1, "alpha")])
        d.check(f"repetition H1 k={k}: pass count equals detection_rate x n_valid_draws",
                npass == as_count(e["detection_rate"] * e["n_valid_draws"]))
    d.copy("rep_n_draws", GS, *RC, f"H1/k{ks[0]}", "n_draws")
    k8subj = d.get(GS, *RC, f"H1/k{ks[2]}", "subjects")
    srcs = [d.src(GS, *RC, f"H1/k{ks[2]}", "subjects")]
    mins, maxs = [], []
    for sub in k8subj:
        mins.append(d.get(PRES, f"grad_{sub}", "per_word_min"))
        maxs.append(d.get(PRES, f"grad_{sub}", "per_word_max"))
        srcs += [d.src(PRES, f"grad_{sub}", "per_word_min"), d.src(PRES, f"grad_{sub}", "per_word_max")]
    d.put("rep_all_retained_min", min(mins), "min",
          "min over the all-playback cohort of the grad per-word retained-playback minimum", srcs)
    d.put("rep_all_retained_max", max(maxs), "max",
          "max over the all-playback cohort of the grad per-word retained-playback maximum", srcs)

    # ---------------- source ROIs, A1/A2 (R-Q3.1 item 6; Table P) ---------------------------------
    MT = ("meg_time_courses",)
    d.copy("n_signs_source", GSRC, *MT, "olc/HG/prho_crossnobis_A1", "n_signs")
    h1span = tuple(d.get(PLAN1, "hypotheses", "H1", "window_ms"))
    for nm, key in (("src_hg_cn_a1", "olc/HG/prho_crossnobis_A1"), ("src_hg_corr_a1", "olc/HG/prho_correlation_A1"),
                    ("src_stg_cn_a1", "olc/STG/prho_crossnobis_A1")):
        cl = d.get(GSRC, *MT, key)["clusters"]
        hit = [i for i, c in enumerate(cl) if c["p_fwer"] < ALPHA_CLUSTER]
        d.check(f"{nm}: exactly one significant cluster, positive",
                len(hit) == 1 and cl[hit[0]]["sign"] == "positive", [(cl[i]["start_ms"], cl[i]["end_ms"]) for i in hit])
        i = hit[0]
        d.copy(f"{nm}_start", GSRC, *MT, key, "clusters", i, "start_ms")
        d.copy(f"{nm}_end", GSRC, *MT, key, "clusters", i, "end_ms")
        d.copy(f"{nm}_p", GSRC, *MT, key, "clusters", i, "p_fwer")

    # ---------------- CTF ratios (caption of the ROI panel; Note X) -------------------------------
    CG = ("ctf_profile", "group", "HG")
    for nm, reg in (("ctf_hg_roi_ratio", "roi"), ("ctf_hg_20mm_ratio", "roi_20mm")):
        vm = d.get(GSRC, *CG, reg, "vertex_mean", "mean")
        vs = d.get(GSRC, *CG, reg, "vertex_share", "mean")
        d.put(nm, vm / vs, "arith", f"group mean CTF energy fraction in HG {reg} / group mean vertex share of {reg}",
              [d.src(GSRC, *CG, reg, "vertex_mean", "mean"), d.src(GSRC, *CG, reg, "vertex_share", "mean")])

    # ---------------- whole-cortex searchlight and source regression (R-Q3.1 item 7) -------------
    def largest(name, rel, key):
        cl = d.get(rel, key)["clusters"]
        i = max(range(len(cl)), key=lambda j: abs(cl[j]["mass"]))
        j = max(range(len(cl)), key=lambda j: cl[j]["n_nodes"])
        d.check(f"{name}: the largest-|mass| cluster is also the largest by vertex count", i == j)
        d.copy(f"{name}_nodes", rel, key, "clusters", i, "n_nodes")
        d.copy(f"{name}_p", rel, key, "clusters", i, "p_fwer")
        d.copy(f"{name}_n", rel, key, "n")
        d.copy(f"{name}_n_signs", rel, key, "n_signs")

    c4w = f"window_{list(d.get(PLAN1, 'c4', 'window_ms'))}"  # key suffix built from the frozen plan's C4 window
    largest("c4_a1_cn", GC4, f"crossnobis/A1/{c4w}")
    largest("srcregr_a1", GREG, f"A1/{c4w}")

    # ---------------- pre-onset clusters (Table P) -------------------------------------------------
    # Scope (orchestrator decision 2026-12-05): every overlap-corrected time course of every model except D --
    # sensors (grad, mag; partial rho and mutual partialling) and the HG/STG source ROIs, both distances.
    # A pre-onset cluster has p_fwer < .05 and ends by onset + half a window (+25 ms), i.e. its last window is
    # centred at or before onset. D's clusters stay in Note X (Table D); they are counted here for the
    # cross-reference row of Table P.
    RT = ("meg_source_roi_time_courses",)
    half_win = (W[0][1] - W[0][0]) / 2
    pre_end = d.put("pre_end_limit_ms", ONSET_MS + half_win, "arith",
                    "word onset (0 ms) + half the analysis window width: latest end of a pre-onset cluster",
                    [d.src(GS, "windows", 0)])
    DATA_ORDER = ("grad", "mag", "HG", "STG")
    KIND_ORDER = ("prho", "mutual")
    DIST_ORDER = ("crossnobis", "correlation")
    MODEL_ORDER = ("A1", "B1", "A2", "V2_legacy32", "V2_M1", "V2_M2", "V2_M3", "EXP_place", "EXP_voicing")

    def model_rank(m):
        return MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER) + int(m.split("_L")[1])

    secs = [(GS, T_MEG), (GT, T_MEG), (GSRC, MT), (GT, RT)]
    tests, d_tests = [], []
    for rel, sec in secs:
        for k in d.get(rel, *sec):
            ver, data, stat = k.split("/")
            kind, dist, mdl = stat.split("_", 2)
            if ver != "olc" or data not in DATA_ORDER:
                continue
            (d_tests if mdl.startswith("D_") else tests).append((rel, sec, k, data, kind, dist, mdl))
    models = {t[6] for t in tests}
    d.check("Table P scope: the non-D models are A1, B1, A2, v2 legacy/M1-M3, place, voicing and the C layers",
            models == set(MODEL_ORDER) | set(d.get(GT, "theory_models", "C", "rdms")), sorted(models))
    tests.sort(key=lambda t: (DATA_ORDER.index(t[3]), KIND_ORDER.index(t[4]), model_rank(t[6]), DIST_ORDER.index(t[5])))
    tsrc = [d.src(rel, *sec) for rel, sec in secs] + [d.src(GS, "windows")]
    ns_sensor, ns_source = d.vals["n_signs_sensor"]["value"], d.vals["n_signs_source"]["value"]

    def pre_hits(rel, sec, k):
        e = d.get(rel, *sec, k)
        out = []
        for i, c in enumerate(e["clusters"]):
            d.check_quiet(c["start_ms"] == W[c["start_win"]][0] and c["end_ms"] == W[c["end_win"]][1])
            by_end = c["end_ms"] <= pre_end
            by_centre = (W[c["end_win"]][0] + W[c["end_win"]][1]) / 2 <= ONSET_MS
            d.check_quiet(by_end == by_centre)
            if c["p_fwer"] < ALPHA_CLUSTER and by_end:
                out.append(i)
        return e, out

    rows, ntests_hit, bad_ns = [], 0, []
    for rel, sec, k, data, kind, dist, mdl in tests:
        e, hit = pre_hits(rel, sec, k)
        if e["n_signs"] != (ns_sensor if data in ("grad", "mag") else ns_source):
            bad_ns.append(k)
        ntests_hit += bool(hit)
        rows += [(rel, sec, k, i, e["clusters"][i]["sign"]) for i in sorted(hit, key=lambda j: e["clusters"][j]["start_ms"])]
    d.check("Table P tests: sensor tests use the sensor sign-pattern count, ROI tests the source count", not bad_ns, bad_ns)
    d.check("every listed cluster's start_ms/end_ms are its first window's start and last window's end, and "
            "'ends by pre_end_limit_ms' equals 'last window centred at or before onset'", d.quiet_ok())
    d.put("pre_n_tests_total", len(tests), "count",
          "overlap-corrected time-course tests, every model except D: grad and mag (partial rho, both distances; "
          "mutual partialling, both distances) and the HG/STG ROIs (both distances)", tsrc)
    d.put("pre_n_clusters", len(rows), "count",
          "clusters with p_fwer < .05 that end by pre_end_limit_ms, over those tests (= rows of Table P)", tsrc)
    d.put("pre_n_tests_hit", ntests_hit, "count", "tests with at least one such cluster", tsrc)
    d.put("pre_n_pos", sum(r[4] == "positive" for r in rows), "count", "positive pre-onset clusters", tsrc)
    d.put("pre_n_neg", sum(r[4] == "negative" for r in rows), "count", "negative pre-onset clusters", tsrc)
    for dt in DATA_ORDER:
        d.put(f"pre_n_clusters_{dt}", sum(r[2].split("/")[1] == dt for r in rows), "count",
              f"pre-onset clusters in the {dt} tests", tsrc)
        d.put(f"pre_n_tests_hit_{dt}", len({r[2] for r in rows if r[2].split("/")[1] == dt}), "count",
              f"{dt} tests with at least one pre-onset cluster", tsrc)
    for n, (rel, sec, k, i, sgn) in enumerate(rows, 1):
        lab = f"{sec[0]} -> {k}, cluster {i}, {sgn}"
        d.copy(f"tabP_r{n:02d}_start", rel, *sec, k, "clusters", i, "start_ms", label=lab)
        d.copy(f"tabP_r{n:02d}_end", rel, *sec, k, "clusters", i, "end_ms", label=lab)
        d.copy(f"tabP_r{n:02d}_p", rel, *sec, k, "clusters", i, "p_fwer", label=lab)
    d.check("Table P contains the STG A2 crossnobis cluster named in the synthesis (R-Q3.1 item 8)",
            any(r[2] == "olc/STG/prho_crossnobis_A2" for r in rows))
    d_rows = []
    for rel, sec, k, *_ in d_tests:
        e, hit = pre_hits(rel, sec, k)
        d_rows += [(k, i) for i in hit]
    d.check("D tests: the same window and end-limit identities hold", d.quiet_ok())
    d.put("d_pre_n_clusters", len(d_rows), "count",
          "model D (both LLMs): clusters with p_fwer < .05 that end by pre_end_limit_ms in the same overlap-corrected "
          "grad, mag, HG and STG tests (listed in Note X, Table D)", [d.src(rel, *sec) for rel, sec in secs])

    # ---------------- R-Q3.2: correlation-distance onset features, regression, mutual partialling -
    h2span = tuple(d.get(PLAN1, "hypotheses", "H2", "window_ms"))
    overlap_cluster("b1_grad_corr", GS, T_MEG, "olc/grad/prho_correlation_B1", h2span)
    overlap_cluster("place_grad_corr", GS, T_MEG, "olc/grad/prho_correlation_EXP_place", h2span)
    overlap_cluster("voicing_grad_corr", GS, T_MEG, "olc/grad/prho_correlation_EXP_voicing", h2span)
    BD = ("baselines_and_decoding",)
    rb = "grad/regr_B1_r_minus_null/H2_window_test"
    d.copy("regr_b1_h2_p", GS, *BD, rb, "p_one_sided")
    d.put("regr_b1_h2_npos", sum(x > 0 for x in d.get(GS, *BD, rb, "per_subject")), "count",
          "participants with per_subject > 0", [d.src(GS, *BD, rb, "per_subject")])
    d.copy("regr_b1_h2_n", GS, *BD, rb, "n")
    mc = overlap_cluster("mut_corr_a1_grad", GS, T_MEG, "olc/grad/mutual_correlation_A1", h1span)
    overlap_cluster("mut_corr_a1_mag", GS, T_MEG, "olc/mag/mutual_correlation_A1", (mc["start_ms"], mc["end_ms"]))
    # Table Y: every cluster (any p) of every olc mutual-partialling time course, grad and mag
    ykeys = [f"olc/{se}/mutual_{di}_{mo}" for se in ("grad", "mag") for di in ("crossnobis", "correlation")
             for mo in ("A1", "B1", "A2")]
    d.put("tabY_n_tests", sum(k in d.get(GS, *T_MEG) for k in ykeys), "count",
          "olc mutual-partialling time courses (grad, mag x crossnobis, correlation x A1, B1, A2) present in the file",
          [d.src(GS, *T_MEG, k) for k in ykeys])
    for sens in ("grad", "mag"):
        for dist in ("crossnobis", "correlation"):
            for mdl in ("A1", "B1", "A2"):
                key = f"olc/{sens}/mutual_{dist}_{mdl}"
                cl = d.get(GS, *T_MEG, key)["clusters"]
                d.put(f"tabY_{sens}_{dist}_{mdl}_ncl", len(cl), "count", "clusters listed in the file (any p)",
                      [d.src(GS, *T_MEG, key, "clusters")])
                for i, c in enumerate(cl):
                    lab = f"{key}, cluster {i}, {c['sign']}"
                    d.copy(f"tabY_{sens}_{dist}_{mdl}_c{i}_start", GS, *T_MEG, key, "clusters", i, "start_ms", label=lab)
                    d.copy(f"tabY_{sens}_{dist}_{mdl}_c{i}_end", GS, *T_MEG, key, "clusters", i, "end_ms", label=lab)
                    d.copy(f"tabY_{sens}_{dist}_{mdl}_c{i}_p", GS, *T_MEG, key, "clusters", i, "p_fwer", label=lab)

    # ---------------- R-Q3.3: common scale, decoding, EEG, nulls ------------------------------------
    z = d.get(GF3, "grad", "z_per_participant")
    zm = d.get(GF3, "grad", "z_mean")
    mf = ("u1_H1", "u1_H2", "F_H1", "F_H2")
    d.put("f3_grad_modelfree_zmin", min(zm[m] for m in mf), "min", "min group-mean z over U1 and F rows (H1, H2)",
          [d.src(GF3, "grad", "z_mean", m) for m in mf])
    d.put("f3_grad_modelfree_zmax", max(zm[m] for m in mf), "max", "max group-mean z over U1 and F rows (H1, H2)",
          [d.src(GF3, "grad", "z_mean", m) for m in mf])
    d.put("f3_grad_modelfree_npos_min", min(sum(x > 0 for x in z[m]) for m in mf), "min",
          "min over U1/F rows of the number of participants with z > 0", [d.src(GF3, "grad", "z_per_participant", m) for m in mf])
    a1rows = ("regr_A1_H1", "decoding_a1pc_H1", "rsa_crossnobis_A1_H1", "rsa_correlation_A1_H1")
    np_ = [sum(x > 0 for x in z[m]) for m in a1rows]
    d.put("f3_grad_a1_npos_min", min(np_), "min", "min over the four A1 method rows of participants with z > 0",
          [d.src(GF3, "grad", "z_per_participant", m) for m in a1rows])
    d.put("f3_grad_a1_npos_max", max(np_), "max", "max over the four A1 method rows of participants with z > 0",
          [d.src(GF3, "grad", "z_per_participant", m) for m in a1rows])
    d.put("f3_grad_gfp_a1_npos", sum(x > 0 for x in z["gfp_A1_H1"]), "count", "participants with GFP-RDM z > 0",
          [d.src(GF3, "grad", "z_per_participant", "gfp_A1_H1")])
    d.put("f3_grad_n", len(z["gfp_A1_H1"]), "count", "participants in the grad common-scale rows",
          [d.src(GF3, "grad", "z_per_participant", "gfp_A1_H1")])
    order = sorted(("regr_A1_H1", "decoding_a1pc_H1", "rsa_correlation_A1_H1", "rsa_crossnobis_A1_H1"), key=lambda m: -zm[m])
    d.check("Fig 3b grad A1 order: regression > decoding > RSA correlation > RSA crossnobis",
            order == ["regr_A1_H1", "decoding_a1pc_H1", "rsa_correlation_A1_H1", "rsa_crossnobis_A1_H1"], order)
    d.check("EEG common scale: RSA crossnobis A1 z > feature regression A1 z",
            d.get(GF3, "eeg", "z_mean", "rsa_crossnobis_A1_H1") > d.get(GF3, "eeg", "z_mean", "regr_A1_H1"))
    # group window tests of the acoustic model across methods (one-sided exact sign-flip, H1 window)
    wt = [(GS, ("hypotheses", "H1/olc/crossnobis")), (GS, ("hypotheses", "H1/olc/correlation")),
          (GS, BD + ("grad/regr_A1_r_minus_null/H1_window_test",)), (GS, BD + ("grad/a1pc_ridge_r_minus_null/H1_window_test",))]
    cnts, ns, srcs = [], set(), []
    for rel, ks_ in wt:
        e = d.get(rel, *ks_)
        cnts.append(as_count(e["p_one_sided"] * e["n_signs"]))
        ns.add(e["n_signs"])
        srcs += [d.src(rel, *ks_, "p_one_sided"), d.src(rel, *ks_, "n_signs")]
    d.check("the four A1 window tests share one n_signs", len(ns) == 1, ns)
    pw = [d.get(rel, *ks_, "p_one_sided") for rel, ks_ in wt]
    d.put("a1_methods_max_p", max(pw), "max", "max over RSA (crossnobis, correlation), feature regression and A1 "
          "decoding of p_one_sided (H1 window tests)", [d.src(rel, *ks_, "p_one_sided") for rel, ks_ in wt])
    d.put("a1_methods_p_count_max", max(cnts), "max", "max over RSA (crossnobis, correlation), feature regression and "
          "A1 decoding of p_one_sided x n_signs (H1 window tests)", srcs)
    # EEG estimation (estimation only; spec 4.4): A1, B1, A2 x both distances, overlap-corrected; prose uses A1 crossnobis
    for mdl, win in (("A1", "H1"), ("B1", "H2"), ("A2", "H1")):
        for dist, dshort in (("crossnobis", "cn"), ("correlation", "corr")):
            EE = ("eeg_estimation", f"{mdl}/olc/{dist}/{win}_window")
            e = d.get(GS, *EE)
            b = f"eeg_{mdl.lower()}_{dshort}"
            d.check(f"EEG {mdl} {dist}: ci95 is the CI of the mean (its midpoint equals the mean) and the window is {win}",
                    abs((e["ci95"][0] + e["ci95"][1]) / 2 - e["mean"]) < 1e-12 and e["window"] == win,
                    [e["ci95"], e["mean"], e["window"]])
            for f in ("n", "mean", "d_z", "mde_d_z"):
                d.copy(f"{b}_{f}", GS, *EE, f)
            for f, j, nm in (("ci95", 0, "ci_lo"), ("ci95", 1, "ci_hi"), ("d_z_ci95", 0, "d_z_ci_lo"), ("d_z_ci95", 1, "d_z_ci_hi")):
                d.copy(f"{b}_{nm}", GS, *EE, f, j)
    ls = d.get(GS, "sanity", "label_shuffle_A1", "mean_over_shuffles_and_subjects")
    d.put("ls_a1_h1_max", max(ls[i] for i in h1w), "max", "max over the H1 windows of the label-shuffle mean partial rho (A1)",
          [d.src(GS, "sanity", "label_shuffle_A1", "mean_over_shuffles_and_subjects"), d.src(GS, "H1_windows")])
    lsb = d.get(GS, "sanity", "label_shuffle_B1", "mean_over_shuffles_and_subjects")
    d.put("ls_b1_h2_max", max(lsb[i] for i in h2w), "max", "max over the H2 windows of the label-shuffle mean partial rho (B1)",
          [d.src(GS, "sanity", "label_shuffle_B1", "mean_over_shuffles_and_subjects"), d.src(GS, "H2_windows")])
    d.copy("regr_a1_null_mean", GS, *BD, "grad/regr_A1_r/stelzer/H1_window_test", "null_mean")
    d.copy("dec_a1_null_mean", GS, *BD, "grad/a1pc_ridge_r/stelzer/H1_window_test", "null_mean")

    # ---------------- R-Q3.4: model C ---------------------------------------------------------------
    layers = d.get(GT, "theory_models", "C", "rdms")
    d.put("c_n_layers", len(layers), "count", "number of C layer RDMs", [d.src(GT, "theory_models", "C", "rdms")])
    rho = d.get(RHO, "full")
    nb = [rho[layers[i]][layers[i + 1]] for i in range(len(layers) - 1)]
    nbs = [d.src(RHO, "full", layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
    d.put("c_neighbour_rho_min", min(nb), "min", "min Spearman rho between adjacent C layer RDMs", nbs)
    d.put("c_neighbour_rho_max", max(nb), "max", "max Spearman rho between adjacent C layer RDMs", nbs)
    ca = [rho[L]["A1"] for L in layers]
    cas = [d.src(RHO, "full", L, "A1") for L in layers]
    d.put("c_a1_rho_min", min(ca), "min", "min Spearman rho between a C layer RDM and A1", cas)
    d.put("c_a1_rho_max", max(ca), "max", "max Spearman rho between a C layer RDM and A1", cas)
    # sensor grad crossnobis: layers with a significant cluster; time groups = connected components of
    # clusters whose window-index ranges share at least one window (no typed time boundaries)
    cls, csrc = [], []
    for L in layers:
        key = f"olc/grad/prho_crossnobis_{L}"
        csrc.append(d.src(GT, *T_MEG, key, "clusters"))
        for c in sig(d.get(GT, *T_MEG, key)["clusters"]):
            cls.append((L, c))
    d.check("C grad crossnobis: every significant cluster positive", all(c["sign"] == "positive" for _, c in cls))
    d.put("c_grad_cn_nlayers", len({L for L, _ in cls}), "count", "C layers with >= 1 significant grad crossnobis cluster", csrc)
    groups = []
    for L, c in sorted(cls, key=lambda x: x[1]["start_win"]):
        if groups and c["start_win"] <= groups[-1]["end_win"]:
            groups[-1]["end_win"] = max(groups[-1]["end_win"], c["end_win"])
            groups[-1]["members"].append((L, c))
        else:
            groups.append({"start_win": c["start_win"], "end_win": c["end_win"], "members": [(L, c)]})
    d.check("C grad crossnobis clusters fall into three time groups", len(groups) == 3,
            [(W[g["start_win"]][0], W[g["end_win"]][1]) for g in groups])
    for gi, g in enumerate(groups, 1):
        mem = g["members"]
        fm = "connected components of significant clusters sharing >= 1 window, ordered by onset; "
        d.put(f"c_grp{gi}_nlayers", len({L for L, _ in mem}), "count", fm + f"group {gi}: number of distinct layers", csrc)
        d.put(f"c_grp{gi}_start", min(c["start_ms"] for _, c in mem), "min", fm + f"group {gi}: earliest cluster start", csrc)
        d.put(f"c_grp{gi}_end", max(c["end_ms"] for _, c in mem), "max", fm + f"group {gi}: latest cluster end", csrc)
    # source ROIs, crossnobis (RT defined in the Table P block)
    rstarts, rends = [], []
    for roi in ("HG", "STG"):
        hitL, src_ = set(), []
        for L in layers:
            key = f"olc/{roi}/prho_crossnobis_{L}"
            src_.append(d.src(GT, *RT, key, "clusters"))
            for c in sig(d.get(GT, *RT, key)["clusters"]):
                hitL.add(L)
                rstarts.append(c["start_ms"])
                rends.append(c["end_ms"])
                d.check(f"C {roi} crossnobis cluster positive ({L})", c["sign"] == "positive")
        d.put(f"c_roi_{roi.lower()}_nlayers", len(hitL), "count", f"C layers with >= 1 significant olc {roi} crossnobis cluster", src_)
    roisrc = [d.src(GT, *RT)]
    d.put("c_roi_start_min", min(rstarts), "min", "earliest start of the significant C crossnobis ROI clusters (HG, STG)", roisrc)
    d.put("c_roi_end_max", max(rends), "max", "latest end of the significant C crossnobis ROI clusters (HG, STG)", roisrc)
    # whole-cortex searchlight
    for dist in ("crossnobis", "correlation"):
        hitL, nodes, src_ = set(), [], []
        for L in layers:
            key = f"{dist}/{L}/{c4w}"
            src_.append(d.src(GTC4, key, "clusters"))
            for c in sig(d.get(GTC4, key)["clusters"]):
                hitL.add(L)
                nodes.append(c["n_nodes"])
                d.check(f"C searchlight {dist} cluster positive ({L})", c["sign"] == "positive")
        tag = "cn" if dist == "crossnobis" else "corr"
        d.put(f"c_sl_{tag}_nlayers", len(hitL), "count", f"C layers with >= 1 significant {dist} searchlight cluster", src_)
        d.put(f"c_sl_{tag}_nodes_min", min(nodes), "min", f"smallest significant {dist} searchlight cluster (vertices)", src_)
        d.put(f"c_sl_{tag}_nodes_max", max(nodes), "max", f"largest significant {dist} searchlight cluster (vertices)", src_)
    # next-word onsets relative to target onset (token table)
    tt_ = d.get(TT)
    lags = sorted(round((r["next_onset_s"] - r["onset_s"]) * MS_PER_S, LAG_DECIMALS) for r in tt_)
    n = len(lags)
    d.check("even number of targets (median = midpoint of the two central lags)", n % 2 == 0, n)
    med = (lags[n // 2 - 1] + lags[n // 2]) / 2
    tsrc_ = [d.src(TT, "*", "next_onset_s"), d.src(TT, "*", "onset_s")]  # "*" = every row of the token table
    d.put("nextword_lag_median_ms", med, "order_statistic",
          "median of (next_onset_s - onset_s) x 1000 over the targets: midpoint of the two central sorted lags", tsrc_)
    d.put("nextword_n_le_median", sum(x <= med for x in lags), "count", "targets whose next word began <= the median lag", tsrc_)
    g2end = d.vals["c_grp2_end"]["value"]
    d.put("nextword_n_le_grp2_end", sum(x <= g2end for x in lags), "count",
          "targets whose next word began <= the end of the second C time group (c_grp2_end)", tsrc_ + csrc)
    d.put("n_targets_tt", n, "count", "rows of the token table", [d.src(TT)])
    d.check("token-table count equals MODELS_FROZEN n_tokens", n == d.get("results_remote/real/models/MODELS_FROZEN.json", "n_tokens"))
    d.check("median next-word lag lies inside the second C time group",
            d.vals["c_grp2_start"]["value"] <= med <= g2end)
    # C mean partial rho over the H1 windows (synthesis section 7 key; not placed in the prose)
    cm = []
    for L in layers:
        m = d.get(GT, *T_MEG, f"olc/grad/prho_crossnobis_{L}", "mean")
        cm.append(sum(m[i] for i in h1w) / len(h1w))
    msrc = [d.src(GT, *T_MEG, f"olc/grad/prho_crossnobis_{L}", "mean") for L in layers] + [d.src(GS, "H1_windows")]
    d.put("c_h1_mean_min", min(cm), "min", "min over layers of the mean group-mean partial rho over the H1 windows", msrc)
    d.put("c_h1_mean_max", max(cm), "max", "max over layers of the mean group-mean partial rho over the H1 windows", msrc)

    # ---------------- model D (Supplementary Note X; Discussion) -----------------------------------
    dn = []
    for M in ("D_q14", "D_g12"):
        for nb_ in ("prev", "next"):
            dn.append((rho[M][f"{M}_{nb_}"], d.src(RHO, "full", M, f"{M}_{nb_}")))
    d.put("d_neighbour_rho_min", min(v for v, _ in dn), "min", "min rho between a D RDM and its own previous/next-word state RDM",
          [s_ for _, s_ in dn])
    d.put("d_neighbour_rho_max", max(v for v, _ in dn), "max", "max rho between a D RDM and its own previous/next-word state RDM",
          [s_ for _, s_ in dn])
    rowsD = []
    for sec in ("time_courses_meg", "time_courses_eeg_descriptive", "meg_source_roi_time_courses"):
        for k, e in d.get(GT, sec).items():
            if "_D_" not in k:
                continue
            for i, c in enumerate(e["clusters"]):
                if c["p_fwer"] < ALPHA_CLUSTER:
                    rowsD.append((sec, k, i, c["sign"]))
    d.put("d_n_clusters", len(rowsD), "count", "significant clusters in every D time course (sensor, EEG, ROI; olc and unc)",
          [d.src(GT, s_) for s_ in ("time_courses_meg", "time_courses_eeg_descriptive", "meg_source_roi_time_courses")])
    for n_, (sec, k, i, sgn) in enumerate(rowsD, 1):
        lab = f"{sec} -> {k}, cluster {i}, {sgn}"
        d.copy(f"tabD_r{n_:02d}_start", GT, sec, k, "clusters", i, "start_ms", label=lab)
        d.copy(f"tabD_r{n_:02d}_end", GT, sec, k, "clusters", i, "end_ms", label=lab)
        d.copy(f"tabD_r{n_:02d}_p", GT, sec, k, "clusters", i, "p_fwer", label=lab)
    nsl = 0
    for k, e in d.get(GTC4).items():
        if "/D_" in k and isinstance(e, dict):
            nsl += len(sig(e["clusters"]))
    d.put("d_sl_n_clusters", nsl, "count", "significant clusters over every D whole-cortex searchlight map",
          [d.src(GTC4, k) for k in d.get(GTC4) if "/D_" in k])
    d.copy("d_sl_n", GTC4, f"crossnobis/D_q14/{c4w}", "n")
    d.copy("d_sl_n_signs", GTC4, f"crossnobis/D_q14/{c4w}", "n_signs")
    d.copy("d_grad_n_signs", GT, *T_MEG, "olc/grad/prho_crossnobis_D_q14", "n_signs")
    d.copy("d_roi_n_signs", GT, *RT, "olc/HG/prho_crossnobis_D_q14", "n_signs")

    # ---------------- N and sign-pattern counts bound to each test's own fields (S-WRITE N1) -------
    def common(name, tests, field, what):
        vals = {d.get(rel, *ks_)[field] for rel, ks_ in tests}
        d.check(f"{name}: every test in the set has the same {field}", len(vals) == 1, sorted(vals))
        return d.put(name, min(vals), "min", f"{field} of {what} (equal in every test of the set; checked)",
                     [d.src(rel, *ks_, field) for rel, ks_ in tests])

    def count_subjects(name, rel, *ks_):
        return d.put(name, len(d.get(rel, *ks_, "subjects")), "count", "number of entries in the test's subjects list",
                     [d.src(rel, *ks_, "subjects")])

    c_grad = [(GT, T_MEG + (f"olc/grad/prho_{di}_{L}",)) for di in ("crossnobis", "correlation") for L in layers]
    common("c_grad_n", c_grad, "n", "the C per-layer gradiometer time courses (olc, both distances)")
    common("c_grad_n_signs", c_grad, "n_signs", "the C per-layer gradiometer time courses (olc, both distances)")
    c_sl = [(GTC4, (f"{di}/{L}/{c4w}",)) for di in ("crossnobis", "correlation") for L in layers]
    common("c_sl_n", c_sl, "n", "the C whole-cortex searchlight maps (C4 window, both distances)")
    common("c_sl_n_signs", c_sl, "n_signs", "the C whole-cortex searchlight maps (C4 window, both distances)")
    d_sens = [(GT, T_MEG + (k_,)) for k_ in d.get(GT, *T_MEG) if "_D_" in k_]
    common("d_grad_n", d_sens, "n", "every D sensor time course (grad, mag; olc, unc; both distances)")
    common("d_sens_n_signs", d_sens, "n_signs", "every D sensor time course (grad, mag; olc, unc; both distances)")
    d_roi = [(GT, RT + (k_,)) for k_ in d.get(GT, *RT) if "_D_" in k_]
    common("d_roi_n", d_roi, "n", "every D source-ROI time course (HG, STG; olc, unc; both distances)")
    common("d_roi_all_n_signs", d_roi, "n_signs", "every D source-ROI time course")
    EEGT = ("time_courses_eeg_descriptive",)
    d_eeg = [(GT, EEGT + (k_,)) for k_ in d.get(GT, *EEGT) if "_D_" in k_]
    common("d_eeg_n", d_eeg, "n", "every D EEG time course (olc, unc; both distances)")
    d_sl = [(GTC4, (k_,)) for k_ in d.get(GTC4) if "/D_" in k_ and isinstance(d.get(GTC4, k_), dict)]
    common("d_sl_all_n", d_sl, "n", "every D whole-cortex searchlight map")
    common("d_sl_all_n_signs", d_sl, "n_signs", "every D whole-cortex searchlight map")
    sens_tests = [(rel, sec + (k_,)) for rel, sec, k_, dt, *_ in tests if dt in ("grad", "mag")]
    roi_tests = [(rel, sec + (k_,)) for rel, sec, k_, dt, *_ in tests if dt in ("HG", "STG")]
    common("pre_sensor_n", sens_tests, "n", "the Table P sensor tests")
    common("pre_sensor_n_signs", sens_tests, "n_signs", "the Table P sensor tests")
    common("pre_roi_n", roi_tests, "n", "the Table P ROI tests")
    common("pre_roi_n_signs", roi_tests, "n_signs", "the Table P ROI tests")
    ytests = [(GS, T_MEG + (k_,)) for k_ in ykeys]
    common("tabY_n", ytests, "n", "the Table Y mutual-partialling time courses")
    common("tabY_n_signs", ytests, "n_signs", "the Table Y mutual-partialling time courses")
    srct = [(GSRC, MT + (k_,)) for k_ in ("olc/HG/prho_crossnobis_A1", "olc/HG/prho_correlation_A1",
                                          "olc/STG/prho_crossnobis_A1")]
    common("src_a1_n", srct, "n", "the A1 ROI time courses cited in R-Q3.1 (HG both distances, STG crossnobis)")
    common("src_a1_n_signs", srct, "n_signs", "the A1 ROI time courses cited in R-Q3.1")
    slt = [(GC4, (f"crossnobis/A1/{c4w}",)), (GREG, (f"A1/{c4w}",))]
    common("c4_srcregr_n", slt, "n", "the A1 crossnobis searchlight and the univariate regression map (C4 window)")
    common("c4_srcregr_n_signs", slt, "n_signs", "the A1 crossnobis searchlight and the univariate regression map")
    eegt = [(GS, ("eeg_estimation", f"{m_}/olc/{di}/{w_}_window")) for m_, w_ in (("A1", "H1"), ("B1", "H2"), ("A2", "H1"))
            for di in ("crossnobis", "correlation")]
    common("eeg_tab_n", eegt, "n", "the six overlap-corrected EEG estimation rows (Table E)")
    count_subjects("nc_n", GS, *NC)
    count_subjects("c8_a1_n", "results_remote/real/group/group_c8_wb.json", "A1")
    count_subjects("c8_dq14_n", "results_remote/real/group/group_c8_wb.json", "D_q14")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    d = Deriver(__file__)
    derive(d)
    out = {
        "description": "Derived numbers for the v3 Q3 text (W-E). Arithmetic, counting, min/max and sorting over v3 result "
                       "files only; 'copy' entries re-expose single leaves whose JSON key contains '/'. Token form: "
                       "{{num:manuscript/derived/q3_derived.json:values/<key>/value|<fmt>}}.",
        "thresholds": {"ALPHA_CLUSTER": "p_fwer < .05 (two-sided cluster tests)",
                       "ONSET_MS": "pre-onset = last window centred at or before word onset",
                       "LAG_DECIMALS": "lags rounded to 1e-6 ms before comparison"},
        "n_values": len(d.vals),
        "values": d.vals,
        "checks": d.checks,
        "checks_all_pass": all(c["pass"] for c in d.checks),
    }
    out["provenance"] = d.prov.block()
    C.dump_json(out, a.out)
    bad = [c for c in d.checks if not c["pass"]]
    print(json.dumps({"out": a.out, "n_values": len(d.vals), "n_checks": len(d.checks), "failed_checks": bad},
                     ensure_ascii=False, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
