#!/usr/bin/env python3
"""chk_r5_stats.py -- EXEC-PIPE 2026-12-09, registry batch R5 (E6/E7 MEG extension). Standard-library recomputation
of the headline group statistics of the N = 14 tree from the per-listener values stored in the same files (no numpy,
no frozen code): for the cross-checks of the R5 spec. It is an in-house recomputation (written by EXEC-PIPE, not by an
independent checker agent) and is labelled as such in every cross-check role.

  group_sensor.json hypotheses (all but */block_permutation): mean of per_subject; one-sided exact sign-flip p over
    all 2^N sign patterns with the frozen tie rule (null >= obs - 1e-12 max(1, |obs|)); n; n_signs.
  group_c16.json fusion and eeg_subsets, every arm and difference: mean, sd (ddof 1), se, t_crit = t(0.975, N - 1)
    (regularised incomplete beta, bisection), t_ci95, d_z = mean / sd; exact sign-flip p (arms one-sided, differences
    two-sided |null| >= |obs| - tol); n_signs = 2^N.
Usage: python3 -I -B chk_r5_stats.py GROUP_SENSOR_JSON GROUP_C16_JSON OUT_JSON"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def betacf(a, b, x):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-16:
            break
    return h


def ibeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    p = 0.5 * ibeta(df / 2.0, 0.5, x)
    return 1.0 - p if t > 0 else p


def t_ppf(q, df):
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def signflip(x, two_sided):
    n = len(x)
    null = []
    for k in range(2 ** n):
        s = 0.0
        for i, v in enumerate(x):
            s += -v if (k >> i) & 1 else v
        null.append(s / n)
    obs = null[0]
    tol = 1e-12 * max(1.0, abs(obs))
    if two_sided:
        c = sum(1 for v in null if abs(v) >= abs(obs) - tol)
    else:
        c = sum(1 for v in null if v >= obs - tol)
    return c / len(null), len(null), c


def describe(x, two_sided):
    n = len(x)
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    se = sd / math.sqrt(n)
    tc = t_ppf(0.975, n - 1)
    p, ns, k = signflip(x, two_sided)
    out = {"n": n, "mean": m, "sd": sd, "se": se, "t_crit": tc, "df": n - 1, "t_ci95": [m - tc * se, m + tc * se],
           "d_z": m / sd, "n_signs": ns, "signflip_count": k}
    out["signflip_p_two_sided" if two_sided else "signflip_p_one_sided"] = p
    return out


def main():
    gs_p, c16_p, out_p = map(Path, sys.argv[1:4])
    gs, c16 = json.loads(gs_p.read_text()), json.loads(c16_p.read_text())
    res = {"what": "in-house standard-library recomputation (EXEC-PIPE) of the N = 14 group statistics from the stored "
                   "per-listener values; cross-check source of registry batch R5",
           "inputs": {str(gs_p): md5(gs_p), str(c16_p): md5(c16_p)}, "hypotheses": {}, "expC": {}, "compare": {}}
    worst = 0.0
    for name, h in gs["hypotheses"].items():
        if "per_subject" not in h:  # block permutation and tau-a entries store no per-listener values
            continue
        x = [float(v) for v in h["per_subject"]]
        p, ns, k = signflip(x, False)
        r = {"n": len(x), "mean": sum(x) / len(x), "p_one_sided": p, "n_signs": ns, "signflip_count": k}
        res["hypotheses"][name] = r
        for f in ("n", "mean", "p_one_sided", "n_signs"):
            d = abs(r[f] - h[f]) / max(1e-300, abs(h[f]))
            worst = max(worst, d)
            res["compare"][f"hypotheses/{name}/{f}"] = d
    for grp in ("fusion", "eeg_subsets"):
        G = c16[grp]
        res["expC"][grp] = {"subjects": G["subjects"], "arms": {}, "differences": {}}
        for sec, two in (("arms", False), ("differences", True)):
            for a, e in G[sec].items():
                r = describe([float(v) for v in e["per_listener"]], two)
                res["expC"][grp][sec][a] = r
                for f in ("mean", "sd", "se", "t_crit", "d_z", "n_signs", "signflip_p_two_sided" if two else
                          "signflip_p_one_sided"):
                    d = abs(r[f] - e[f]) / max(1e-300, abs(e[f]))
                    worst = max(worst, d)
                    res["compare"][f"{grp}/{sec}/{a}/{f}"] = d
                for i in (0, 1):
                    d = abs(r["t_ci95"][i] - e["t_ci95"][i]) / max(1e-300, abs(e["t_ci95"][i]))
                    worst = max(worst, d)
                    res["compare"][f"{grp}/{sec}/{a}/t_ci95/{i}"] = d
    res["max_rel_diff_vs_stored"] = worst
    res["ok"] = worst < 1e-9
    res["script"], res["script_md5"] = str(Path(__file__).resolve()), md5(__file__)
    res["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1) + "\n")
    print("max rel diff vs stored:", worst, "ok:", res["ok"], "values compared:", len(res["compare"]))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
