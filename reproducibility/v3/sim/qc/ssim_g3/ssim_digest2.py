"""S-SIM digest addendum: M1 vs U2/U3 pairs and RSA-vs-univariate union counts (E2, MNE, maxstat, 20 mm)."""
import sys, json
sys.path.insert(0, "/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3/sim/qc/ssim_g3")
import ssim_digest as sd  # re-runs the main extraction (deterministic) and exposes paired()
from ssim_g3 import RES, OUT
out = {}
for mod in ("meg", "eeg"):
    idx = {}
    with open(RES / f"outcomes_{mod}.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "signal" and r["level"] == "E2" and r["inference"] == "maxstat" and r["kernel"] == "MNE" and int(r["sl_radius"]) == 20:
                idx.setdefault((r["code"], r["method"]), {})[(r["cell_key"], r["r"])] = r
    for code in sd.CODES + ["all"]:
        cs = sd.CODES if code == "all" else [code]
        get = lambda m: {k: v for c in cs for k, v in idx[(c, m)].items()}
        o = {f"M1-U2": sd.paired(get("M1"), get("U2")), "M1-U3": sd.paired(get("M1"), get("U3"))}
        R = {m: get(m) for m in ("U1", "U2", "U3", "M1", "M2")}
        keys = sorted(R["U1"])
        tr = lambda r: r["outcome"] in sd.TRUE
        rsa = lambda k: tr(R["M1"][k]) or tr(R["M2"][k])
        uni = lambda k: tr(R["U1"][k]) or tr(R["U2"][k]) or tr(R["U3"][k])
        uni_plain = lambda k: tr(R["U1"][k]) or tr(R["U3"][k])
        o["union_true"] = {"n": len(keys), "RSA_not_UNI(U1,U2,U3)": sum(rsa(k) and not uni(k) for k in keys),
                           "UNI_not_RSA": sum(uni(k) and not rsa(k) for k in keys),
                           "RSA_not_U1U3": sum(rsa(k) and not uni_plain(k) for k in keys),
                           "U1U3_not_RSA": sum(uni_plain(k) and not rsa(k) for k in keys)}
        out[f"{mod}|{code}"] = o
(OUT / "G2_DIGEST_NUMBERS_addendum.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v["union_true"], {c: {x: v[c][x] for x in ("n_both", "ple_geo_diff_median_ipsi", "ple_geo_diff_ci", "A_det_B_not", "B_det_A_not", "A_true_B_not_true", "B_true_A_not_true", "fc_diff_mean", "fc_diff_ci")} for c in ("M1-U2", "M1-U3")})
