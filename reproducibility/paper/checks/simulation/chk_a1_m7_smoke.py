"""CHK-SIM addendum-1 check: m7 companion on the real smoke outcome records (copy in my folder) vs an independent loop
and vs the frozen P3 pair counts in the smoke predictions.json. Imports my verified copy of the wrapper and frozen code."""
import sys, json, gzip, math
sys.dont_write_bytecode = True
A1 = (__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3/sim/chk_sim/a1run")
sys.path.insert(0, A1 + "/code_a1")
import q2_addendum1_eval as A
E = A.E
res = sys.argv[1]
src = []
with gzip.open(res + "/outcomes.jsonl.gz", "rt") as fh:
    for line in fh:
        r = json.loads(line)
        if r["key"] != "sensor":
            src.append(r)
by = E._table(src)
w = A.p3_peak_companion(by)
pairs = {}
for x in src:
    if x["key"] in ("EEG|U1", "MEG|U1"):
        pairs.setdefault((x["cell_idx"], x["r"]), {})[x["key"]] = x
n = nb = fe = fm = 0
for p in pairs.values():
    e, m = p["EEG|U1"], p["MEG|U1"]
    if e["eu20"]["detected"] and m["eu20"]["detected"]:
        nb += 1
        if math.isfinite(e["spread_mm"]) and math.isfinite(m["spread_mm"]):
            n += 1
            fe += e["global_peak_d_eu"] > 20.0
            fm += m["global_peak_d_eu"] > 20.0
pred = json.load(open(res + "/predictions.json"))["predictions"]["P3"]
out = {"wrapper": w, "independent": {"n_pairs": n, "n_both_eu20": nb, "EEG_far": fe, "MEG_far": fm},
       "frozen_P3": {"n_both_detect_20mm": pred["n_both_detect_20mm"], "n_nonfinite_dropped": pred["n_nonfinite_dropped"]},
       "match": (w["n_pairs_p3_test"], w["n_pairs_both_eu20"], w["EEG"]["n_far"], w["MEG"]["n_far"]) == (n, nb, fe, fm)
                and nb == pred["n_both_detect_20mm"] and nb - n == pred["n_nonfinite_dropped"],
       "gpd_values": sorted((x["key"], x["cell_key"], round(x["global_peak_d_eu"], 2)) for x in src if x["key"] in ("EEG|U1", "MEG|U1"))}
print(json.dumps({k: out[k] for k in ("independent", "frozen_P3", "match")}))
json.dump(out, open(sys.argv[2], "w"), indent=1)
