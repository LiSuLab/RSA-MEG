"""Spec 3.8 Q2: settings trade-off (noise-covariance regularisation x searchlight radius), MNE, mixed code, E2,
HG-15 and STG-15, MEG and EEG. Metrics per setting: RDM fidelity at the patch-centre searchlight (primary reference
= true model RDM; secondary = noise-free patch-activity RDM), SD and geodesic PLE of the max-statistic-thresholded
group map (detected realisations). Pareto front on (fidelity up, SD down) with bootstrap fronts (realisations
resampled, n_boot_front). No single optimal setting is declared.
DV-B10: the crossnobis family has a third factor, within-searchlight noise normalisation (full = M2, diagonal = M2d,
none = M2e); its front is taken jointly over covariance x radius x normalisation ("<site>|crossnobis"). M1 keeps
covariance x radius. Main effects and stored bootstrap fronts (FIX-B9) are Step 2.
  q2_pareto.py --modality meg [--test]  -> results/q2_pareto_<mod>.json
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, RESULTS, utcnow, write_json, provenance, log

import numpy as np

Q = CFG["q2"]
COV_OF = {"MNE": "shrunk", "MNE_iso": "isotropic", "MNE_emp": "empirical"}
NORM_OF = {m: n for n, m in Q["normalisations"].items()}          # M2 -> full, M2d -> diagonal, M2e -> none
FAMILY = {"M1": "M1", **{m: "crossnobis" for m in NORM_OF}}


def pareto(fid, sd):
    """Indices not dominated: no other point has fid >= and sd <= with one strict."""
    idx = []
    for i in range(len(fid)):
        if not (np.isfinite(fid[i]) and np.isfinite(sd[i])):
            continue
        dom = False
        for j in range(len(fid)):
            if j != i and np.isfinite(fid[j]) and np.isfinite(sd[j]) and fid[j] >= fid[i] and sd[j] <= sd[i] and (fid[j] > fid[i] or sd[j] < sd[i]):
                dom = True
                break
        if not dom:
            idx.append(i)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="meg")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-tag", default="default")
    a = ap.parse_args()
    t0 = utcnow()
    base = (RESULTS / "g1_test" / a.test_tag) if a.test else RESULTS
    src = base / f"outcomes_{a.modality}.jsonl"
    data = {}
    with open(src) as fh:
        for line in fh:
            r = json.loads(line)
            if r["inference"] != "maxstat" or r["kernel"] not in COV_OF or r["method"] not in FAMILY or "ple_geo" not in r:
                continue
            if not a.test and not (r["kind"] == "signal" and r["code"] == Q["code"] and r["level"] == Q["level"]
                                   and r["site"] in Q["sites"] and float(r["radius"]) == Q["radius_mm"]):
                continue
            data.setdefault((r["site"], FAMILY[r["method"]]), {}).setdefault((r["kernel"], r["sl_radius"], r["method"]), {})[r["file"]] = r
    rng = np.random.default_rng([CFG["seed_master"], 38])
    out = {"modality": a.modality, "test_mode": a.test, "fronts": {}}
    for (site, meth), settings in sorted(data.items()):
        keys = sorted(settings)
        files = sorted(set.intersection(*[set(settings[k]) for k in keys]))
        if not files:
            continue

        def metrics(fsel):
            fid, sd, ple = [], [], []
            for k in keys:
                rs = [settings[k][f] for f in fsel]
                fid.append(np.mean([r.get("fidelity_model", np.nan) for r in rs]))
                d = [r for r in rs if r["detected"]]
                sd.append(np.median([r["sd"] for r in d]) if d else np.nan)
                ple.append(np.median([r["ple_geo"] for r in d]) if d else np.nan)
            return np.array(fid), np.array(sd), np.array(ple)
        fid, sd, ple = metrics(files)
        front = pareto(fid, sd)
        cnt = np.zeros(len(keys))
        for _ in range(Q["n_boot_front"]):
            fb = list(rng.choice(files, len(files), replace=True))
            f_, s_, _p = metrics(fb)
            for i in pareto(f_, s_):
                cnt[i] += 1
        rows = []
        for i, k in enumerate(keys):
            rs = [settings[k][f] for f in files]
            rows.append({"covariance": COV_OF[k[0]], "kernel": k[0], "radius_mm": k[1], "method": k[2],
                         "normalisation": NORM_OF.get(k[2], "correlation (M1)"), "fidelity_model_mean": float(fid[i]),
                         "fidelity_noisefree_mean": float(np.mean([r.get("fidelity_noisefree", np.nan) for r in rs])),
                         "sd_median_detected": float(sd[i]), "ple_geo_median_detected": float(ple[i]),
                         "n_detected": int(sum(r["detected"] for r in rs)), "n": len(rs),
                         "on_front": i in front, "bootstrap_front_frequency": float(cnt[i] / Q["n_boot_front"])})
        out["fronts"][f"{site}|{meth}"] = {"n_realisations": len(files), "settings": rows}
    out["note"] = "No single optimal setting is declared (spec 3.8)."
    out["provenance"] = provenance(__file__, inputs=[src], start=t0)
    write_json(base / f"q2_pareto_{a.modality}{'_TEST' if a.test else ''}.json", out)
    log(f"q2 pareto {a.modality}: {list(out['fronts'])}")


if __name__ == "__main__":
    main()
