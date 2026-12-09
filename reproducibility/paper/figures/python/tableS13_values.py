"""tableS13_values.py -- EXEC-FIGD v4: values for Table S13 (S5 retired; FIG_SPEC_V4 r1 §6, S1 m13).
One record per Q2 crossnobis setting: 2 modalities x 2 sites (HG, STG) x 45 settings = 180 records, each field with its v3
key num:results_remote/sim/q2_pareto_<m>.json:fronts/<site>|crossnobis/settings/<i>/<field> (numeric leaves; strings and
booleans carry their JSON path, as the v3 base index holds numeric leaves only). Output: $F/out/TableS13_values.json."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4figlib as FL  # noqa: E402

OUT = FL.OUT / "TableS13_values.json"           # v4figlib OUT = $F/out
SITES = ["HG", "STG"]
NUM = [("radius_mm", ["radius_mm"]), ("n_detected", ["n_detected"]), ("n_realisations", ["n"]),
       ("sd_median_detected_mm", ["sd_median_detected"]), ("sd_ci95_lo_mm", ["sd_ci95", 0]),
       ("sd_ci95_hi_mm", ["sd_ci95", 1])]
TXT = [("covariance", ["covariance"]), ("normalisation", ["normalisation"]), ("method", ["method"]),
       ("kernel", ["kernel"]), ("on_front", ["on_front"])]


def main():
    recs, inputs = [], {}
    for mod in ("meg", "eeg"):
        p = FL.SIM / f"q2_pareto_{mod}.json"
        inputs[FL.rel(p)] = FL.md5(p)
        q = json.loads(p.read_text())
        assert q["modality"] == mod
        rel = f"results_remote/sim/q2_pareto_{mod}.json"
        for site in SITES:
            fk = f"{site}|crossnobis"
            st = q["fronts"][fk]["settings"]
            assert len(st) == 45
            for i, s in enumerate(st):
                assert s["index"] == i and s["n"] == 25
                rec = {"modality": mod, "site": site, "setting_index": i, "source": FL.rel(p), "source_md5": inputs[FL.rel(p)]}
                for name, path in NUM:
                    v = s
                    for k in path:
                        v = v[k]
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        assert s["n_detected"] == 0 and name.startswith("sd_")
                        rec[name] = {"value": None, "key": None,
                                     "note": "no detected realisation (n_detected = 0); the source stores NaN/null"}
                    else:
                        rec[name] = {"value": v, "key": FL.num_key(rel, ["fronts", fk, "settings", i] + path)}
                for name, path in TXT:
                    rec[name] = {"value": s[path[0]], "json_path": "/".join(["fronts", fk, "settings", str(i)] + path)}
                recs.append(rec)
    assert len(recs) == 180
    doc = {"what": "Table S13 values: one record per Q2 crossnobis setting (modality x site x 45 settings); n_detected of "
                   "n_realisations (25); sd = point-spread SD in mm, median over detected realisations, with its 95 % "
                   "bootstrap CI; on_front = on the Pareto front (fidelity vs SD)", "n_records": len(recs),
           "records": recs, "inputs_md5": inputs, "code_md5": FL.md5(Path(__file__))}
    OUT.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print("TableS13_values", len(recs), FL.md5(OUT))


if __name__ == "__main__":
    main()
