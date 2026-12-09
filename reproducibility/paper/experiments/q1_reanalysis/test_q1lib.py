"""Unit tests for q1lib on toy data with known answers. Run: python -B test_q1lib.py (exit 0 = all pass)."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1lib as q  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))


# 1. criteria on hand-made records
r_none = {"outcome": "none", "detected": False, "ple_eu": 3.0, "ple_geo": 3.0, "contralateral_peak": False}
r_ot = {"outcome": "only_true", "detected": True, "ple_eu": 0.0, "ple_geo": 0.0, "contralateral_peak": False}
r_tpf = {"outcome": "true_plus_false", "detected": True, "ple_eu": 10.0, "ple_geo": 10.5, "contralateral_peak": False}
r_of = {"outcome": "only_false", "detected": True, "ple_eu": 10.0001, "ple_geo": 9.0, "contralateral_peak": False}
r_contra = {"outcome": "only_false", "detected": True, "ple_eu": 8.0, "ple_geo": 10000.0, "contralateral_peak": True}
r_nan = {"outcome": "only_false", "detected": True, "ple_eu": float("nan"), "ple_geo": None, "contralateral_peak": False}
exp = {  # preset, clean, any, eu10, eu20, geo10
    "none": (0, 0, 0, 0, 0, 0), "ot": (1, 1, 1, 1, 1, 1), "tpf": (1, 0, 1, 1, 1, 0),
    "of": (0, 0, 1, 0, 1, 1), "contra": (0, 0, 1, 1, 1, 0), "nan": (0, 0, 1, 0, 0, 0)}
for nm, rec in [("none", r_none), ("ot", r_ot), ("tpf", r_tpf), ("of", r_of), ("contra", r_contra), ("nan", r_nan)]:
    got = tuple(int(q.crit(rec, c)) for c in ("preset", "clean", "any", "eu10", "eu20", "geo10"))
    check(f"crit_{nm}", got == exp[nm], f"{got} vs {exp[nm]}")

# 2. parse_cell
check("parse_pure", q.parse_cell("eeg_pure_pattern_STG_15_E2") ==
      {"modality": "eeg", "code": "pure_pattern", "site": "STG", "radius": 15, "level": "E2"})
check("parse_uniform", q.parse_cell("meg_uniform_HG_5_S2")["code"] == "uniform")

# 3. binomial two-sided p: brute force over the null distribution; scipy agreement
for n in [0, 1, 2, 5, 10, 17, 40]:
    for b in range(n + 1):
        probs = [math.comb(n, k) * 0.5 ** n for k in range(n + 1)]
        p_le = sum(probs[:b + 1]); p_ge = sum(probs[b:])
        brute = min(1.0, 2 * min(p_le, p_ge)) if n else 1.0
        got = q.binom_two_sided(b, n)
        ok = abs(got - brute) < 1e-12
        if n:
            ok = ok and abs(got - binomtest(b, n, 0.5).pvalue) < 1e-12
        check(f"binom2s_n{n}_b{b}", ok, f"{got} {brute}")

# 4. stratified exact McNemar: exact enumeration of the conditional null on a toy 3-stratum example equals Bin(N, 1/2)
strata = [(3, 1), (0, 2), (4, 0)]
N = sum(b + c for b, c in strata); Bobs = sum(b for b, c in strata)
# enumerate every assignment of each stratum's discordant pairs (each pair M1-only w.p. 1/2)
dist = {}
for bits in itertools.product([0, 1], repeat=N):
    s = sum(bits)
    dist[s] = dist.get(s, 0) + 0.5 ** N
p_enum = min(1.0, 2 * min(sum(v for k, v in dist.items() if k <= Bobs), sum(v for k, v in dist.items() if k >= Bobs)))
res = q.stratified_exact_mcnemar(strata)
check("mcnemar_toy_B", res["B_M1_only"] == 7 and res["C_other_only"] == 3 and res["N_discordant"] == 10)
check("mcnemar_toy_p_enum", abs(res["p_two_sided"] - p_enum) < 1e-12, f"{res['p_two_sided']} vs {p_enum}")
check("mcnemar_toy_p_known", abs(res["p_two_sided"] - 0.34375) < 1e-12, f"{res['p_two_sided']}")  # 2*P(B>=7|10)=2*176/1024
check("mcnemar_toy_scipy", abs(res["p_two_sided"] - res["p_two_sided_scipy_binomtest"]) < 1e-12)
check("mcnemar_toy_or", abs(res["conditional_odds_ratio_B_over_C"] - 7 / 3) < 1e-12)
# stratified convolution of per-stratum binomials == Bin(N,1/2) (numerical convolution)
from scipy.stats import binom
conv = np.array([1.0])
for b, c in strata:
    conv = np.convolve(conv, binom.pmf(np.arange(b + c + 1), b + c, 0.5))
check("mcnemar_conv_equals_binom", np.allclose(conv, binom.pmf(np.arange(N + 1), N, 0.5), atol=1e-15))
res0 = q.stratified_exact_mcnemar([(0, 0), (0, 0)])
check("mcnemar_no_discordant", res0["p_two_sided"] == 1.0 and res0["N_discordant"] == 0)

# 5. Holm: textbook example p = (0.01, 0.04, 0.03, 0.005), m = 4 -> sorted 0.005, 0.01, 0.03, 0.04
adj = q.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
expd = {"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06}
check("holm_textbook", all(abs(adj[k] - v) < 1e-12 for k, v in expd.items()), str(adj))
adj2 = q.holm({"a": 0.5, "b": 0.6})
check("holm_cap", abs(adj2["a"] - 1.0) < 1e-12 and abs(adj2["b"] - 1.0) < 1e-12, str(adj2))

# 6. Clopper-Pearson known values: 42/500 -> stored v3 values (thresholds_meg.json MNE|F|20)
lo, hi = q.clopper_pearson(42, 500)
check("cp_42_500", abs(lo - 0.061209058608347654) < 1e-12 and abs(hi - 0.1118483012454121) < 1e-12, f"{lo} {hi}")
lo, hi = q.clopper_pearson(0, 10)
check("cp_0_10", lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 10))) < 1e-12, f"{hi}")

# 7. tiers: ascending order, equal parts, tie-break behaviour
cells = [f"c{i:02d}" for i in range(9)]
prim = {c: v for c, v in zip(cells, [5, 1, 3, 3, 9, 7, 2, 3, 0])}
parts = q.tiers(cells, prim)
check("tiers_sizes", [len(p) for p in parts] == [3, 3, 3])
check("tiers_order", [prim[c] for p in parts for c in p] == sorted(prim.values()))
# stable name order inside the tie (value 3: c02, c03, c07)
check("tiers_name_tiebreak", parts[1] == ["c02", "c03", "c07"], str(parts))
tb = {"c02": 0.9, "c03": 0.1, "c07": 0.5}
tb.update({c: 0.0 for c in cells if c not in tb})
parts2 = q.tiers(cells, prim, tb)
check("tiers_custom_tiebreak", parts2[1] == ["c03", "c07", "c02"], str(parts2))
bt = q.boundary_ties(cells, prim, parts)
check("boundary_ties", bt[0]["tie_straddles_boundary"] is False and bt[1]["tie_straddles_boundary"] is False, str(bt))
prim3 = {c: v for c, v in zip(cells, [0, 0, 0, 0, 1, 1, 1, 1, 1])}
bt3 = q.boundary_ties(cells, prim3, q.tiers(cells, prim3))
check("boundary_ties_detect", bt3[0]["tie_straddles_boundary"] is True and bt3[0]["n_cells_with_lower_value"] == 4, str(bt3))

# 8. rounding
check("round1_half_up", q.round1(0.25) == 0.3 and q.round1(-34.35) == -34.4 and q.round1(11.377836) == 11.4)
check("round1_neg", q.round1(-48.84) == -48.8 and q.round1(-0.05) == -0.1)

# 9. bootstrap: deterministic with a seed; CI contains the median for a symmetric sample
rng = np.random.default_rng(q.seed_for("test"))
s = q.summarise([1, 2, 3, 4, 5, None, float("nan")], 1000, rng)
check("summarise_n_median", s["n"] == 5 and s["median"] == 3.0 and s["ci95"][0] <= 3.0 <= s["ci95"][1], str(s))
check("seed_deterministic", q.seed_for("a", 1) == q.seed_for("a", 1) and q.seed_for("a", 1) != q.seed_for("a", 2))

# 10. spatial dispersion: two equal-weight points at distance 1 and 3 from the centroid -> sqrt(5)
xyz = np.array([[1.0, 0, 0], [0, 3.0, 0], [0, 0, 7.0]])
w = np.array([2.0, 2.0, 5.0])
check("sd_toy", abs(q.spatial_dispersion(w, np.array([True, True, False]), xyz, np.zeros(3)) - math.sqrt(5)) < 1e-12)

n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
for name, ok, det in RESULTS:
    if not ok:
        print("FAIL", name, det)
print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} unit tests passed")
sys.exit(1 if n_fail else 0)
