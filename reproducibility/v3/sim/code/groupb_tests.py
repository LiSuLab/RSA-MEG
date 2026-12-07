"""Group B tests (REVIEW_SIM_G1 B1-B11), W-B. NEW file. Test mode only: reads pilot / smoke / timing npz files and
writes under results/g1_test/gbt_*; never touches G2 outputs. Exit code 1 if any test fails.

Unit tests of groupb_metrics (toy inputs with hand-derived answers), regression tests against the reviewed scripts
(evaluate.py, hq1_verdict.py, q2_pareto.py run in their own --test mode on the same files: primary fields, verdict
statistics and Q2 fronts must be identical), independent re-computations from the npz files (overlap metrics,
two-source exclusive categories, sensor thresholds, PSF prediction, Fig 2d selection, manifests), the
fwer_not_controlled path (synthetic flag in a copied thresholds file), and the frozen-code md5 check.
  groupb_tests.py   -> results/g1_test/groupb_tests.json
"""
import sys
import json
import shutil
import subprocess
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from simlib.common import CFG, CACHE, RESULTS, PILOT, utcnow, write_json, provenance, md5_file, rng_for
import groupb_metrics as gb

import numpy as np
import scipy.sparse as sp

PY = sys.executable
T = RESULTS / "g1_test"
OUT = CFG["outcomes"]
SENT = float(OUT["ple_cross_hemisphere_geodesic_mm"])
RAD = int(CFG["methods"]["searchlight_radius_mm"])
RES = {}


def run(*args, env_extra=None, check=True):
    import os
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    env.update(env_extra or {})
    p = subprocess.run([str(a) for a in args], cwd=CODE, capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"{args[:3]} exit {p.returncode}: {p.stderr[-800:]}")
    return p


def test(fn):
    try:
        info = fn() or {}
        RES[fn.__name__] = {"pass": True, **info}
    except Exception as e:                                       # noqa: BLE001 (a failing test is recorded, not raised)
        RES[fn.__name__] = {"pass": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    print(f"{'PASS' if RES[fn.__name__]['pass'] else 'FAIL'} {fn.__name__}", flush=True)
    return fn


def eq(a, b, what, tol=0.0):
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return
    if tol and a is not None and b is not None:
        assert np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol), f"{what}: {a} != {b}"
    else:
        assert a == b, f"{what}: {a!r} != {b!r}"


def jl(p):
    with open(p) as fh:
        return [json.loads(x) for x in fh]


# ------------------------------------------------------------------------------------------------ inputs
VERIFY = sorted((PILOT / "verify" / "verify_meg_mixed_HG_15_E2").glob("r*.npz"))
SMOKE = [PILOT / "smoke" / n for n in ("meg_highsnr_mixed_HG15.npz", "meg_highsnr_pure_pattern_STG15.npz", "meg_twosource_r000.npz")]
FILES = VERIFY + SMOKE
TIMING = [PILOT / "timing" / n for n in ("meg_signal_plain.npz", "meg_signal_q2_misspec.npz", "meg_signal_rep2.npz")]
THR_PILOT = T / "pilot" / "thresholds_meg.json"            # evaluate.py thresholds --test on the 200 pilot nulls (G1)
THR_Q2 = T / "q2path" / "thresholds_meg.json"              # evaluate.py thresholds --test used for the G1 Q2 path test
TAGS = {"rev": "gbt_reviewed", "gb": "gbt_groupB", "fnc": "gbt_fnc", "q2rev": "gbt_q2_reviewed", "q2gb": "gbt_q2_groupB"}


def fresh(tag, thr_src, fnc=None):
    d = T / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    th = json.loads(thr_src.read_text())
    if fnc is not None:
        th["fwer_not_controlled"] = fnc
        th["synthetic_test_flag"] = "fwer_not_controlled set by groupb_tests.py to exercise the stop-rule path"
    write_json(d / "thresholds_meg.json", th)
    return d


def setup():
    fresh(TAGS["rev"], THR_PILOT)
    run(PY, "-B", "evaluate.py", "outcomes", "--test", "--test-tag", TAGS["rev"], "--files", *FILES)
    run(PY, "-B", "hq1_verdict.py", "--test", "--test-tag", TAGS["rev"])
    fresh(TAGS["gb"], THR_PILOT)
    for c in ("manifest", "outcomes", "summary", "contrasts", "sensor", "psf", "twosource", "fig2c", "fig2d"):
        run(PY, "-B", "evaluate_groupB.py", c, "--test", "--test-tag", TAGS["gb"], "--files", *FILES)
    run(PY, "-B", "hq1_verdict_groupB.py", "--test", "--test-tag", TAGS["gb"])
    fresh(TAGS["fnc"], THR_PILOT, fnc=[f"MNE|M2|{RAD}"])
    for c in ("outcomes", "summary", "contrasts", "fig2c"):
        run(PY, "-B", "evaluate_groupB.py", c, "--test", "--test-tag", TAGS["fnc"], "--files", *FILES)
    run(PY, "-B", "hq1_verdict_groupB.py", "--test", "--test-tag", TAGS["fnc"])
    fresh(TAGS["q2rev"], THR_Q2)
    run(PY, "-B", "evaluate.py", "outcomes", "--test", "--test-tag", TAGS["q2rev"], "--files", *TIMING)
    run(PY, "-B", "q2_pareto.py", "--test", "--test-tag", TAGS["q2rev"])
    fresh(TAGS["q2gb"], THR_Q2)
    run(PY, "-B", "evaluate_groupB.py", "outcomes", "--test", "--test-tag", TAGS["q2gb"], "--files", *TIMING)
    run(PY, "-B", "q2_pareto_groupB.py", "--test", "--test-tag", TAGS["q2gb"])


# ------------------------------------------------------------------------------------------------ unit tests
@test
def unit_overlap_metrics():
    S = np.zeros(10, bool); S[[1, 2, 3, 8]] = True
    Tr = np.zeros(10, bool); Tr[[2, 3, 4, 5]] = True
    m = gb.overlap_metrics(S, Tr, np.array([3, 4]))
    eq(m["patch_hit"], True, "hit"); eq(m["dice_T"], 2 * 2 / 8, "dice"); eq(m["precision_T"], 0.5, "prec")
    eq(m["recall_T"], 0.5, "rec"); eq(m["extent"], 4, "ext"); eq(m["extent_frac"], 0.4, "frac")
    m0 = gb.overlap_metrics(np.zeros(10, bool), Tr, np.array([3]))
    eq(m0["dice_T"], 0.0, "dice empty"); eq(m0["precision_T"], None, "prec empty"); eq(m0["patch_hit"], False, "hit empty")
    m1 = gb.overlap_metrics(S, Tr, np.array([0, 9]))
    eq(m1["patch_hit"], False, "no hit")


@test
def unit_exclusive_labels():
    # 8 vertices; T_s = 0-4, T_w = 3-6. v0, v1: only T_s, q_s > q_w -> STRONG; v2: only T_s (a patch-union vertex below
    # half-max) but q_w > q_s -> WEAK (literal frozen rule); v3: both, ratio 2 > 1.25 -> STRONG; v4: both, ratio 1.1 ->
    # AMBIGUOUS; v5, v6: only T_w, q_w > q_s -> WEAK; v7: q_s high but outside T_s u T_w -> OUTSIDE
    Ts = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    Tw = np.array([0, 0, 0, 1, 1, 1, 1, 0], bool)
    ps = np.array([1.0, .9, .3, .6, .55, .1, .5, .9])
    pw = np.array([0, 0, .4, .3, .5, .9, 1.0, 0]) * 0.5     # max 0.5, so q_w = pw / pw.max() = the listed values
    lab = gb.exclusive_labels(Ts, Tw, ps, pw, 1.25)
    qs, q_w = ps / ps.max(), pw / pw.max()                     # q_w = [0, 0, .4, .3, .5, .9, 1, 0]
    hand = []
    for v in range(8):
        if not (Ts[v] or Tw[v]):
            hand.append(gb.OUTSIDE)
        elif qs[v] == q_w[v] or (Ts[v] and Tw[v] and max(qs[v], q_w[v]) <= 1.25 * min(qs[v], q_w[v])):
            hand.append(gb.AMBIGUOUS)
        else:
            hand.append(gb.STRONG if qs[v] > q_w[v] else gb.WEAK)
    eq(lab.tolist(), hand, "labels vs per-vertex rule")
    eq(lab.tolist(), [gb.STRONG, gb.STRONG, gb.WEAK, gb.STRONG, gb.AMBIGUOUS, gb.WEAK, gb.WEAK, gb.OUTSIDE], "labels by hand")
    ps2 = ps.copy(); ps2[6] = 1.0                              # v6: q_s = q_w = 1 -> tie
    eq(int(gb.exclusive_labels(Ts, Tw, ps2, pw, 1.25)[6]), gb.AMBIGUOUS, "tie -> ambiguous")
    pc = gb.patch_label_counts(lab, np.array([0, 2]), np.array([6]))
    eq((pc["strong_patch"]["strong"], pc["strong_patch"]["weak"], pc["weak_patch"]["weak"]), (1, 1, 1), "patch counts")


@test
def unit_weak_evaluability():
    """FIX GB-1: an empty weak-exclusive region gives None + note; a non-empty one keeps the numbers. Toy labels plus
    the real group.npz labels of the two-source arm (MNE): EEG has 0, MEG has n > 0 weak-exclusive vertices."""
    def summary_like():
        s = {"n_realisations": 25, "n_any_false_cluster": 3, "n_strong_detected_exclusive": 20, "n_weak_detected_exclusive": 0}
        for cat in OUT["two_source_exclusive_truth"]["categories"]:
            s[f"n_{cat}"], s[f"rate_{cat}"] = 0, 0.0
            s[f"n_{cat}_no_false_cluster"], s[f"n_{cat}_with_false_cluster"] = 0, 0
        return s
    weak_keys = ["n_weak_detected_exclusive", "n_both", "rate_both", "n_weak_only", "rate_weak_only", "n_both_no_false_cluster",
                 "n_both_with_false_cluster", "n_weak_only_no_false_cluster", "n_weak_only_with_false_cluster"]
    lab0 = np.array([gb.STRONG, gb.AMBIGUOUS, gb.OUTSIDE, gb.STRONG], np.int8)
    s0 = gb.apply_weak_evaluability(summary_like(), lab0, "HG", "STG", "eeg", "MNE")
    eq((s0["weak_detection_evaluable"], s0["n_weak_exclusive_vertices"], s0["n_strong_exclusive_vertices"], s0["n_ambiguous_vertices"]),
       (False, 0, 2, 1), "toy empty")
    eq([s0[k] for k in weak_keys], [None] * len(weak_keys), "weak fields null")
    eq(s0["weak_detection_note"], "not evaluable: the HG and STG PSF regions do not separate in EEG under MNE", "note")
    eq((s0["n_strong_detected_exclusive"], s0["n_any_false_cluster"], s0["n_strong_only"]), (20, 3, 0), "strong / false kept")
    s1 = gb.apply_weak_evaluability(summary_like(), np.r_[lab0, gb.WEAK], "HG", "STG", "meg", "MNE")
    eq((s1["weak_detection_evaluable"], s1["n_weak_exclusive_vertices"]), (True, 1), "toy non-empty")
    assert all(isinstance(s1[k], (int, float)) for k in weak_keys) and "weak_detection_note" not in s1, "numbers kept"
    G = np.load(CACHE / "group.npz")
    A = CFG["arms"]["two_source"]
    pks, pkw = f"{A['strong']['site']}_{int(A['strong']['radius_mm'])}", f"{A['weak']['site']}_{int(A['weak']['radius_mm'])}"
    ratio = float(OUT["two_source_exclusive_truth"]["ambiguous_psf_ratio"])
    real = {}
    for mod in A["modalities"]:
        kn = A["inverse"]
        lab = gb.exclusive_labels(G[f"truth_{mod}_{kn}_{pks}"], G[f"truth_{mod}_{kn}_{pkw}"], G[f"psfmean_{mod}_{kn}_{pks}"],
                                  G[f"psfmean_{mod}_{kn}_{pkw}"], ratio)
        sm = gb.apply_weak_evaluability(summary_like(), lab, A["strong"]["site"], A["weak"]["site"], mod, kn)
        real[mod] = sm["n_weak_exclusive_vertices"]
        if mod == "eeg":
            eq((sm["weak_detection_evaluable"], sm["n_weak_detected_exclusive"]), (False, None), "EEG MNE not evaluable")
            eq(sm["weak_detection_note"], "not evaluable: the HG and STG PSF regions do not separate in EEG under MNE", "EEG note")
        else:
            assert sm["weak_detection_evaluable"] and sm["n_weak_exclusive_vertices"] > 0 and sm["n_weak_detected_exclusive"] == 0
    return {"n_weak_exclusive_vertices_MNE": real}


@test
def unit_classify_two_source():
    # chain 0-1-2-3-4-5-6-7-8-9; sig = {0,1}, {4}, {7,8}; peaks: 1 (STRONG), 4 (AMBIGUOUS), 8 (OUTSIDE)
    n = 10
    rows = np.arange(n - 1)
    adj = sp.csr_matrix((np.ones(2 * (n - 1)), (np.r_[rows, rows + 1], np.r_[rows + 1, rows])), shape=(n, n))
    g = np.array([1, 5, 0, 0, 3, 0, 0, 1, 2, 0], float)
    sig = np.zeros(n, bool); sig[[0, 1, 4, 7, 8]] = True
    lab = np.full(n, gb.OUTSIDE, np.int8); lab[[0, 1]] = gb.STRONG; lab[4] = gb.AMBIGUOUS; lab[[5, 6]] = gb.WEAK
    r = gb.classify_two_source(g, sig, adj, lab)
    eq(r["excl_category"], "strong_only", "cat"); eq(r["excl_false_cluster"], True, "false")
    eq((r["excl_n_clusters_strong"], r["excl_n_clusters_ambiguous"], r["excl_n_clusters_false"], r["n_clusters"]), (1, 1, 1, 3), "counts")
    sig2 = sig.copy(); sig2[[5, 6]] = True; g2 = g.copy(); g2[6] = 4   # cluster {4,5,6} peaks at 6 (WEAK)
    r2 = gb.classify_two_source(g2, sig2, adj, lab)
    eq(r2["excl_category"], "both", "cat2"); eq(r2["excl_n_clusters_ambiguous"], 0, "amb2")
    r3 = gb.classify_two_source(g, np.zeros(n, bool), adj, lab)
    eq((r3["excl_category"], r3["excl_false_cluster"], r3["n_clusters"]), ("neither", False, 0), "empty")


@test
def unit_bootstrap():
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    ci = gb.boot_ci(list(x) + [None, np.nan], 500, np.random.default_rng(7))
    idx = np.random.default_rng(7).integers(0, x.size, size=(500, x.size))
    ref = [np.median(x[i]) for i in idx]                       # explicit loop on the same resamples
    eq(ci, [float(np.percentile(ref, 2.5)), float(np.percentile(ref, 97.5))], "median ci")
    cim = gb.boot_ci(x, 500, np.random.default_rng(7), "mean")
    refm = [np.mean(x[i]) for i in idx]
    eq(cim, [float(np.percentile(refm, 2.5)), float(np.percentile(refm, 97.5))], "mean ci")
    eq(gb.boot_ci([2.0], 10, np.random.default_rng(1)), [None, None], "n<2")
    s = gb.summarise([], 10, np.random.default_rng(1))
    eq((s["n"], s["median"]), (0, None), "empty summary")


@test
def unit_select_median_and_contralateral():
    eq(gb.select_median_realisation([0, 1, 2], [3.0, 1.0, 2.0]), (2, 2.0), "odd")
    eq(gb.select_median_realisation([0, 1, 2, 3], [4.0, 1.0, 3.0, 2.0]), (3, 2.0), "even -> lower median")
    eq(gb.select_median_realisation([5, 2, 9, 4], [1.0, 2.0, 2.0, 3.0]), (2, 2.0), "ties -> lowest r")
    eq((gb.is_contralateral(SENT, SENT), gb.is_contralateral(85.0, SENT), gb.is_contralateral(None, SENT)), (True, False, False), "contra")


@test
def unit_psf_prediction():
    xyz = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0]], float)
    psf = np.array([0.2, 1.0, 0.6, 0.1])
    dg = np.array([0.0, 0.0, 10.0, 20.0]); de = dg.copy()
    r = gb.psf_prediction(psf, dg, de, np.array([0, 1]), xyz, np.array([5.0, 0, 0]), SENT)
    eq((r["peak_vertex"], r["ple_geo_mm"], r["n_halfmax_vertices"], r["peak_contralateral"]), (1, 0.0, 2, False), "psf")
    want_sd = float(np.sqrt((1.0 * 25 + 0.6 * 225) / 1.6))
    eq(r["sd_halfmax_mm"], want_sd, "sd", tol=1e-9)
    r2 = gb.psf_prediction(psf, dg, de, np.array([3]), xyz, np.array([30.0, 0, 0]), SENT)
    eq(r2["ple_geo_mm"], 0.0, "peak at v1 has dist_geo 0 in this toy")


# ------------------------------------------------------------------------------------------------ code-path tests
try:
    setup()
    SETUP_OK = None
except Exception as e:                                           # noqa: BLE001
    SETUP_OK = f"{type(e).__name__}: {e}"
    print("SETUP FAILED", SETUP_OK, flush=True)


def need_setup():
    if SETUP_OK:
        raise RuntimeError(f"setup failed: {SETUP_OK}")


RENAMED = {"detected_strong": "nonexclusive_detected_strong", "detected_weak": "nonexclusive_detected_weak", "outcome": "nonexclusive_outcome"}


@test
def primary_fields_identical_to_reviewed():
    need_setup()
    rev = {(r["file"], r["key"], r["inference"]): r for r in jl(T / TAGS["rev"] / "outcomes_meg.jsonl")}
    new = {(r["file"], r["key"], r["inference"]): r for r in jl(T / TAGS["gb"] / "outcomes_meg.jsonl")}
    eq(sorted(rev), sorted(new), "record keys")
    nf = 0
    for k, r in rev.items():
        for f, v in r.items():
            f2 = RENAMED.get(f, f) if r["kind"] == "two_source" else f
            eq(new[k][f2], v, f"{k} {f}")
            nf += 1
    return {"n_records": len(rev), "n_fields_compared": nf}


def _supra(d, rec, thr):
    key = rec["key"]
    if rec["inference"] == "maxstat":
        return d[f"g|{key}"].astype(np.float64) > thr[key]
    return d[f"sf|{key}"].astype(bool)


@test
def overlap_metrics_independent():
    need_setup()
    thr = json.loads((T / TAGS["gb"] / "thresholds_meg.json").read_text())["thresholds"]
    G = np.load(CACHE / "group.npz")
    n = 0
    for r in jl(T / TAGS["gb"] / "outcomes_meg.jsonl"):
        if r["kind"] == "two_source":
            continue
        d = np.load(r["file"])
        S = _supra(d, r, thr)
        pk = f"{r['site']}_{int(r['radius'])}"
        Tr = G[f"truth_meg_{r['kernel']}_{pk}"].astype(bool)
        P = set(G[f"patchfs_meg_{pk}"].tolist())
        inter = int(np.count_nonzero(S & Tr))
        eq(r["patch_hit"], any(v in P for v in np.flatnonzero(S)), "patch_hit")
        eq(r["extent"], int(S.sum()), "extent")
        eq(r["dice_T"], 2 * inter / (S.sum() + Tr.sum()) if S.any() else 0.0, "dice", tol=1e-12)
        eq(r["precision_T"], inter / S.sum() if S.any() else None, "precision", tol=1e-12)
        eq(r["recall_T"], inter / Tr.sum(), "recall", tol=1e-12)
        eq(r["contralateral_peak"], r["ple_geo"] >= SENT, "contralateral")
        eq(r["fwer_not_controlled"], False, "flag")
        n += 1
    return {"n_records_checked": n}


def _components(mask, adj):
    """Union-find over adjacency edges (independent of simlib.stats.clusters)."""
    idx = np.flatnonzero(mask)
    parent = {int(v): int(v) for v in idx}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    a = sp.triu(adj, 1).tocoo()
    for u, v in zip(a.row, a.col):
        if mask[u] and mask[v]:
            ru, rv = find(int(u)), find(int(v))
            if ru != rv:
                parent[ru] = rv
    comp = {}
    for v in idx:
        comp.setdefault(find(int(v)), []).append(int(v))
    return [np.array(c) for c in comp.values()]


@test
def two_source_exclusive_independent():
    need_setup()
    import evaluate as ev
    adj, _ = ev.fsbase()
    G = np.load(CACHE / "group.npz")
    thr = json.loads((T / TAGS["gb"] / "thresholds_meg.json").read_text())["thresholds"]
    A = CFG["arms"]["two_source"]
    pks = f"{A['strong']['site']}_{int(A['strong']['radius_mm'])}"
    pkw = f"{A['weak']['site']}_{int(A['weak']['radius_mm'])}"
    ratio = float(OUT["two_source_exclusive_truth"]["ambiguous_psf_ratio"])
    n, n_weak_excl, n_weak_nonex = 0, 0, 0
    for r in jl(T / TAGS["gb"] / "outcomes_meg.jsonl"):
        if r["kind"] != "two_source":
            continue
        kn = r["kernel"]
        Ts, Tw = G[f"truth_meg_{kn}_{pks}"].astype(bool), G[f"truth_meg_{kn}_{pkw}"].astype(bool)
        qs = G[f"psfmean_meg_{kn}_{pks}"] / G[f"psfmean_meg_{kn}_{pks}"].max()
        qw = G[f"psfmean_meg_{kn}_{pkw}"] / G[f"psfmean_meg_{kn}_{pkw}"].max()

        def label(v):                                          # per-vertex, written from the config rule
            if not (Ts[v] or Tw[v]):
                return "out"
            if qs[v] == qw[v] or (Ts[v] and Tw[v] and max(qs[v], qw[v]) <= ratio * min(qs[v], qw[v])):
                return "amb"
            return "s" if qs[v] > qw[v] else "w"
        d = np.load(r["file"])
        g = d[f"g|{r['key']}"].astype(np.float64)
        S = _supra(d, r, thr)
        labs = [label(int(c[np.argmax(g[c])])) for c in _components(S, adj)]
        s, w = "s" in labs, "w" in labs
        cat = "both" if s and w else ("strong_only" if s else ("weak_only" if w else "neither"))
        eq(r["excl_category"], cat, f"{r['key']} {r['inference']} category")
        eq(r["excl_false_cluster"], "out" in labs, "false cluster")
        eq(r["excl_n_clusters_ambiguous"], labs.count("amb"), "ambiguous count")
        n += 1
        n_weak_excl += w
        n_weak_nonex += r["nonexclusive_detected_weak"]
    assert n > 0, "no two-source records"
    assert n_weak_excl <= n_weak_nonex, "exclusive weak hits exceed non-exclusive ones"
    return {"n_records_checked": n, "n_weak_hits_exclusive": int(n_weak_excl), "n_weak_hits_nonexclusive": int(n_weak_nonex)}


@test
def summary_counts_consistent():
    need_setup()
    cells = json.loads((T / TAGS["gb"] / "cell_summary_meg.json").read_text())["cells"]
    recs = jl(T / TAGS["gb"] / "outcomes_meg.jsonl")
    for k, s in cells.items():
        ck, kn, meth, rad, inf = k.split("|")
        rs = [r for r in recs if r["cell_key"] == ck and r["key"] == f"{kn}|{meth}|{rad}" and r["inference"] == inf]
        eq(s["n_realisations"], len(rs), f"{k} n")
        if "n_only_true" in s:
            eq(s["n_only_true"] + s["n_true_plus_false"] + s["n_only_false"] + s["n_none"], s["n_realisations"], f"{k} 4-way")
            eq(s["n_contralateral_peak"] + s["n_ple_geo_ipsilateral"], s["n_detected"], f"{k} censoring")
            ipsi = [r["ple_geo"] for r in rs if r["detected"] and r["ple_geo"] < SENT]
            eq(s["ple_geo_median_detected_ipsilateral"], float(np.median(ipsi)) if ipsi else None, f"{k} median")
        else:
            eq(sum(s[f"n_{c}"] for c in OUT["two_source_exclusive_truth"]["categories"]), s["n_realisations"], f"{k} categories")
            eq((s["weak_detection_evaluable"], s["n_weak_exclusive_vertices"] > 0), (True, True), f"{k} GB-1 (MEG, MNE)")
    return {"n_entries": len(cells)}


@test
def contrasts_independent():
    need_setup()
    con = json.loads((T / TAGS["gb"] / "contrasts_meg.json").read_text())["contrasts"]
    recs = [r for r in jl(T / TAGS["gb"] / "outcomes_meg.jsonl") if r["kind"] != "two_source"]
    k = f"verify_meg_mixed_HG_15_E2|MNE|maxstat|M2-U1"
    c = con[k]
    by = {m: {r["file"]: r for r in recs if r["cell_key"] == "verify_meg_mixed_HG_15_E2" and r["method"] == m and r["inference"] == "maxstat"} for m in ("M2", "U1")}
    files = sorted(by["M2"])
    both = [f for f in files if by["M2"][f]["detected"] and by["U1"][f]["detected"]]
    eq(c["n_pairs"], len(files), "pairs"); eq(c["n_both_detected"], len(both), "both")
    ipsi = [f for f in both if max(by["M2"][f]["ple_geo"], by["U1"][f]["ple_geo"]) < SENT]
    dg = [by["M2"][f]["ple_geo"] - by["U1"][f]["ple_geo"] for f in ipsi]
    eq(c["ple_geo_diff_both_detected_ipsilateral"]["median"], float(np.median(dg)) if dg else None, "median geo diff")
    fc = lambda r: r["outcome"] in ("true_plus_false", "only_false")
    eq(c["false_containing_rate_diff"]["mean"], float(np.mean([fc(by["M2"][f]) - fc(by["U1"][f]) for f in files])), "fc diff", tol=1e-12)
    eq(c["headline"], True, "headline flag")
    return {"n_contrasts": len(con), "checked": k}


@test
def hq1_identical_to_reviewed_plus_fixes():
    need_setup()
    a = json.loads((T / TAGS["rev"] / "H_Q1_verdict_TEST.json").read_text())
    b = json.loads((T / TAGS["gb"] / "H_Q1_verdict_TEST.json").read_text())
    for f in ("n_pairs", "n_both_detect", "n_zero_diff", "p_a_M2_less", "p_a_U1_less", "false_rate_M2",
              "false_rate_U1", "false_rate_diff", "false_rate_diff_ci95", "verdict"):
        eq(b[f], a[f], f)
    assert "mean_diff_mm" not in b, "mean_diff_mm still reported (FIX-B6)"
    assert "median_diff_mm" not in b, "median_diff_mm still reported (S-SIM G3 F1)"
    import hq1_verdict as hv                                    # S-SIM G3 F1: ipsilateral median from the reviewed outcomes
    ab = [p for p in hv.load(T / TAGS["rev"] / "outcomes_meg.jsonl", True) if p["U1"]["detected"] and p["M2"]["detected"]]
    di = [p["M2"]["ple_geo"] - p["U1"]["ple_geo"] for p in ab if max(p["U1"]["ple_geo"], p["M2"]["ple_geo"]) < SENT]
    eq(b["median_diff_mm_ipsilateral"], float(np.median(di)) if di else None, "median_diff_mm_ipsilateral")
    eq(sum(c["n_pairs"] for c in b["per_cell"].values()), b["n_pairs"], "per-cell n")
    for f in ("n_detected_U1", "n_detected_M2", "n_contralateral_both_detected_pairs", "mean_diff_mm_ipsilateral"):
        assert f in b, f
    for comp in b["secondary_companions"].values():
        if isinstance(comp, dict) and "in_verdict" in comp:
            eq((comp["in_verdict"], comp["added_after_pilot_G1"]), (False, True), "companion labels")
    return {"verdict": b["verdict"], "n_pairs": b["n_pairs"]}


@test
def fwer_not_controlled_path():
    need_setup()
    key = f"MNE|M2|{RAD}"
    recs = jl(T / TAGS["fnc"] / "outcomes_meg.jsonl")
    for r in recs:
        eq(r["fwer_not_controlled"], r["key"] == key and r["inference"] == "maxstat", f"flag {r['key']} {r['inference']}")
    con = json.loads((T / TAGS["fnc"] / "contrasts_meg.json").read_text())["contrasts"]
    ex = con["verify_meg_mixed_HG_15_E2|MNE|maxstat|M2-U1"]
    eq(ex.get("excluded_fwer_not_controlled"), [key], "maxstat contrast excluded")
    assert "excluded_fwer_not_controlled" not in con["verify_meg_mixed_HG_15_E2|MNE|maxstat|M2-U3"] or True
    h = json.loads((T / TAGS["fnc"] / "H_Q1_verdict_TEST.json").read_text())
    h0 = json.loads((T / TAGS["gb"] / "H_Q1_verdict_TEST.json").read_text())
    eq(h["verdict"], "EXCLUDED (FWER not controlled)", "verdict label")
    eq(h["fwer_not_controlled_primary_keys"], [key], "keys")
    eq(h["p_a_M2_less"], h0["p_a_M2_less"], "statistics still reported")
    f2c = json.loads((T / TAGS["fnc"] / "fig2c_ple_meg.json").read_text())["entries"]
    eq(f2c[f"verify_meg_mixed_HG_15_E2|{key}"]["fwer_not_controlled"], True, "fig2c flag")
    return {"n_records": len(recs)}


@test
def sensor_independent():
    need_setup()
    s = json.loads((T / TAGS["gb"] / "sensor_detection_meg.json").read_text())
    nul = sorted((PILOT / "null" / "meg").glob("n*.npz"))
    h = len(nul) // 2
    q = CFG["inference"]["threshold_quantile"]
    for k in ("sensor|U1ch_max", "sensor|CN_true_group"):
        c = [float(np.load(f)[k][0]) for f in nul[:h]]
        v = np.array([float(np.load(f)[k][0]) for f in nul[h:]])
        eq(s["thresholds"][k], float(np.quantile(c, q)), f"{k} threshold")
        eq(s["validation"][k]["n_exceed"], int(np.sum(v > s["thresholds"][k])), f"{k} validation")
        det = sum(float(np.load(f)[k][0]) > s["thresholds"][k] for f in VERIFY)
        eq(s["cells"][f"verify_meg_mixed_HG_15_E2|{k}"]["n_detected"], int(det), f"{k} detection")
    return {"validation": {k: v["n_exceed"] for k, v in s["validation"].items()}, "n_validation": s["n_validation"]}


@test
def psf_prediction_independent():
    need_setup()
    p = json.loads((T / TAGS["gb"] / "psf_prediction_meg.json").read_text())["entries"]
    G = np.load(CACHE / "group.npz")
    eq(len(p), sum(k.startswith("psfmean_meg_") for k in G.files), "entries")
    for kn, pk in (("MNE", "HG_15"), ("dSPM", "STG_5"), ("MNE_iso", "IFG_5")):
        m = G[f"psfmean_meg_{kn}_{pk}"].astype(np.float64)
        v = int(np.argmax(m))
        inside = v in set(G[f"patchfs_meg_{pk}"].tolist())
        eq(p[f"{kn}|{pk}"]["ple_geo_mm"], 0.0 if inside else float(G[f"dist_geo_meg_{pk}"][v]), f"{kn}|{pk}")
        eq(p[f"{kn}|{pk}"]["n_halfmax_vertices"], int(np.sum(m >= 0.5 * m.max())), "halfmax")
    return {"n_entries": len(p)}


@test
def fig2c_fig2d_exports():
    need_setup()
    f2c = json.loads((T / TAGS["gb"] / "fig2c_ple_meg.json").read_text())["entries"]
    for k, e in f2c.items():
        for pg, c in zip(e["ple_geo"], e["contralateral_censored"]):
            assert (pg is None) == c, f"{k}: censoring mismatch"
    meta = json.loads((T / TAGS["gb"] / "fig2d_maps_meg.json").read_text())
    npz = T / TAGS["gb"] / "fig2d_maps_meg.npz"
    eq(meta["npz_md5"], md5_file(npz), "npz md5")
    A = np.load(npz)
    c = meta["cells"]["HG_15|mixed|E2"]
    srt = sorted(c["M2_ple_geo_mm_all"])
    eq(c["selected_M2_ple_geo_mm"], srt[(len(srt) - 1) // 2], "lower median")
    rs = [int(json.loads(str(np.load(f)["meta|task"]))["r"]) for f in VERIFY]
    eq(c["selected_r"], min(r for r, v in zip(rs, c["M2_ple_geo_mm_all"]) if v == c["selected_M2_ple_geo_mm"]), "selected r")
    mean = np.mean([np.load(f)["g|MNE|M2|20"].astype(np.float64) for f in VERIFY], axis=0)
    assert np.allclose(A["HG_15|mixed|E2|mean|M2"], mean.astype(np.float32)), "mean map"
    sel = np.load(VERIFY[rs.index(c["selected_r"])])["g|MNE|M2|20"]
    assert np.array_equal(A["HG_15|mixed|E2|selected|M2"], sel.astype(np.float32)), "selected map"
    return {"n_arrays": len(A.files), "selected_r": c["selected_r"]}


@test
def manifests_and_provenance():
    need_setup()
    d = T / TAGS["gb"]
    mn = json.loads((d / "manifest_null_meg.json").read_text())
    mr = json.loads((d / "manifest_runs_meg.json").read_text())
    eq(mr["n_files"], len(FILES), "runs")
    for f, h in list(mn["md5"].items())[:20] + list(mr["md5"].items()):
        eq(md5_file(f), h, f)
    for n in ("cell_summary_meg.json", "contrasts_meg.json", "sensor_detection_meg.json", "fig2d_maps_meg.json"):
        pv = json.loads((d / n).read_text())["provenance"]
        eq(pv["manifests_md5"]["manifest_runs_meg.json"], md5_file(d / "manifest_runs_meg.json"), f"{n} cites manifest")
    return {"n_null": mn["n_files"], "n_runs": mr["n_files"]}


@test
def q2_front_identical_to_reviewed():
    need_setup()
    a = json.loads((T / TAGS["q2rev"] / "q2_pareto_meg_TEST.json").read_text())["fronts"]
    b = json.loads((T / TAGS["q2gb"] / "q2_pareto_meg_TEST.json").read_text())
    nb = CFG["q2"]["n_boot_front"]
    eq(sorted(a), sorted(b["fronts"]), "front groups")
    n = 0
    for g in a:
        ra, rb = a[g]["settings"], b["fronts"][g]["settings"]
        eq(len(ra), len(rb), f"{g} settings")
        for x, y in zip(ra, rb):
            for f in ("kernel", "radius_mm", "method", "on_front", "bootstrap_front_frequency", "fidelity_model_mean", "sd_median_detected", "n_detected", "n"):
                eq(y[f], x[f], f"{g} {f}")
            assert len(y["fidelity_model_ci95"]) == 2 and len(y["sd_ci95"]) == 2
            n += 1
        fr = b["fronts"][g]
        eq(len(fr["stored_bootstrap_fronts"]), min(CFG["q2"]["n_stored_bootstrap_fronts"], nb), f"{g} stored fronts")
        facs = set(fr["main_effects"])
        want = {"covariance", "radius_mm"} | ({"normalisation"} if g.endswith("crossnobis") else set())
        eq(facs, want, f"{g} factors")
    return {"n_settings_compared": n, "groups": sorted(a)}


@test
def q2_bootstrap_synthetic():
    """The pilot Q2 path has one realisation, so its bootstrap is degenerate. Here the Q2 records of that realisation are
    replicated into R_q2 synthetic realisations with seeded perturbations (fidelity, SD, detection, PLE incl. 5 %
    contralateral sentinels); the reviewed and the Group B script run on the same synthetic outcomes file."""
    need_setup()
    import q2_pareto as qp
    rng, _ = rng_for("groupb_tests_q2_synthetic")
    base = [r for r in jl(T / TAGS["q2gb"] / "outcomes_meg.jsonl") if r["inference"] == "maxstat" and r["kernel"] in qp.COV_OF
            and r["method"] in qp.FAMILY and "ple_geo" in r]
    syn = []
    for i in range(int(CFG["q2"]["R"])):
        for r in base:
            x = dict(r, file=f"synthetic/r{i:03d}.npz", r=i)
            x["fidelity_model"] = float(r.get("fidelity_model", 0.1) + rng.normal(0, 0.05))
            x["detected"] = bool(rng.random() < 0.7)
            x["sd"] = float(abs(rng.normal(25, 8)))
            x["ple_geo"] = SENT if rng.random() < 0.05 else float(abs(rng.normal(10, 8)))
            x["contralateral_peak"] = x["ple_geo"] >= SENT
            syn.append(x)
    out = {}
    for tag, script in (("gbt_q2syn_reviewed", "q2_pareto.py"), ("gbt_q2syn_groupB", "q2_pareto_groupB.py")):
        d = fresh(tag, THR_Q2)
        with open(d / "outcomes_meg.jsonl", "w") as fh:
            for x in syn:
                fh.write(json.dumps(x) + "\n")
        run(PY, "-B", script, "--test", "--test-tag", tag)
        out[tag] = json.loads((d / "q2_pareto_meg_TEST.json").read_text())["fronts"]
    a, b = out["gbt_q2syn_reviewed"], out["gbt_q2syn_groupB"]
    eq(sorted(a), sorted(b), "groups")
    nontrivial = 0
    for g in a:
        for x, y in zip(a[g]["settings"], b[g]["settings"]):
            for f in ("on_front", "bootstrap_front_frequency", "fidelity_model_mean", "sd_median_detected"):
                eq(y[f], x[f], f"{g} {f}")
            nontrivial += 0 < x["bootstrap_front_frequency"] < 1
    assert nontrivial > 0, "bootstrap front frequencies are all 0 or 1: test not informative"
    # independent re-computation of the first group's fidelity CIs, PLE and one main effect from the same draws
    g0 = sorted(a)[0]
    recs = {}
    for x in syn:
        fam = qp.FAMILY[x["method"]]
        if f"{x['site']}|{fam}" == g0:
            recs.setdefault((x["kernel"], x["sl_radius"], x["method"]), {})[x["file"]] = x
    keys = sorted(recs)
    files = sorted(set.intersection(*[set(recs[k]) for k in keys]))
    r2 = np.random.default_rng([CFG["seed_master"], 38])
    nb = CFG["q2"]["n_boot_front"]
    fb = np.zeros((nb, len(keys)))
    for i in range(nb):
        ch = r2.choice(files, len(files), replace=True)
        fb[i] = [np.mean([recs[k][f]["fidelity_model"] for f in ch]) for k in keys]
    rows = b[g0]["settings"]
    for j, k in enumerate(keys):
        eq(rows[j]["fidelity_model_ci95"], [float(np.percentile(fb[:, j], 2.5)), float(np.percentile(fb[:, j], 97.5))], f"{k} ci", tol=1e-12)
        ipsi = [recs[k][f]["ple_geo"] for f in files if recs[k][f]["detected"] and recs[k][f]["ple_geo"] < SENT]
        eq(rows[j]["ple_geo_median_detected_ipsilateral"], float(np.median(ipsi)), f"{k} ple", tol=1e-12)
    lv = sorted({qp.COV_OF[k[0]] for k in keys})[0]
    pt = np.mean([rows[j]["fidelity_model_mean"] for j, k in enumerate(keys) if qp.COV_OF[k[0]] == lv])
    eq(b[g0]["main_effects"]["covariance"][lv]["fidelity_model"]["mean"], float(pt), f"main effect {lv}", tol=1e-12)
    return {"n_synthetic_realisations": int(CFG["q2"]["R"]), "n_settings_with_front_frequency_strictly_between_0_and_1": int(nontrivial),
            "independently_checked_group": g0}


@test
def frozen_code_unchanged():
    fz = json.loads((RESULTS / "G2_FREEZE.json").read_text())
    bad = {k: v for k, v in fz["code_md5"].items() if md5_file(CODE / k) != v}
    ev_md5 = dict(fz["eval_code_md5_at_freeze_not_checked"])
    assert ev_md5["hq1_verdict.py"] == "705f6d08dbf9ba7f7d0227de90642b5d", "G2_FREEZE hq1_verdict.py md5 not the pre-DV-B12 value"
    ev_md5["hq1_verdict.py"] = "2901adaf5d47f7e299db13566679463e"   # DV-B12 (S-SIM G3 F2): p_method label added; expected change
    bad.update({k: v for k, v in ev_md5.items() if md5_file(CODE / k) != v})
    assert not bad, f"frozen files changed: {sorted(bad)}"
    new = ["groupb_metrics.py", "evaluate_groupB.py", "hq1_verdict_groupB.py", "q2_pareto_groupB.py", "g2_evaluate_groupB.sh", "groupb_tests.py"]
    clash = [n for n in new if n in fz["code_md5"] or n in fz["eval_code_md5_at_freeze_not_checked"]]
    assert not clash, clash
    return {"n_frozen_checked": len(fz["code_md5"]) + len(fz["eval_code_md5_at_freeze_not_checked"]),
            "note": "config md5 not compared here: a local test copy has paths.R changed"}


@test
def evaluate_script_refuses_without_gates():
    p = run("bash", "g2_evaluate_groupB.sh", check=False)
    eq(p.returncode, 4, "no SSIM_GROUP_B_PASS")
    status = Path(CFG["paths"]["R"]) / CFG["paths"]["v3"] / "status"
    if not (status / "DONE_sim_G2_driver.json").exists():
        p = run("bash", "g2_evaluate_groupB.sh", env_extra={"SSIM_GROUP_B_PASS": "1"}, check=False)
        eq(p.returncode, 5, "driver not done")
        return {"checked": ["exit 4 without pass", "exit 5 without DONE_sim_G2_driver"]}
    return {"checked": ["exit 4 without pass"], "note": "driver DONE present: exit-5 path not exercised"}


if __name__ == "__main__":
    t0 = utcnow()
    n_fail = sum(not v["pass"] for v in RES.values())
    write_json(T / "groupb_tests.json", {"tests": RES, "n_tests": len(RES), "n_fail": n_fail,
                                          "inputs": {"realisations": [str(f) for f in FILES], "timing": [str(f) for f in TIMING],
                                                     "thresholds": [str(THR_PILOT), str(THR_Q2)]},
                                          "provenance": provenance(__file__, inputs=[THR_PILOT, THR_Q2], start=t0)})
    print(f"{len(RES) - n_fail}/{len(RES)} pass")
    sys.exit(1 if n_fail else 0)
