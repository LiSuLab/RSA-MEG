"""CHK-SIM results check 1 (sensor arm, ungated): thresholds = numpy linear 0.95 quantile of the null statistic over n0000-n0499;
realised FWER on n0500-n0999 with own Clopper-Pearson 95 % CI; detections in every run file (value > threshold) compared with the
executor's sensor outcome records and summary.json sensor tables. Own code; reads $Q2 read-only; writes argv[1]."""
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import beta

V = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3"))
Q2 = V / "sim" / "q2mod"


def cp(x, n, conf=0.95):
    a = 1 - conf
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return [lo, hi]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
thr_ex = json.loads((Q2 / "results" / "thresholds.json").read_text())
keys = list(thr_ex["thresholds_sensor"].keys())
d0 = np.load(Q2 / "null" / "n0000.npz")
keys_in_file = sorted(f for f in d0.files if f.startswith("sensor|"))
vals = {k: np.empty(1000) for k in keys}
for i in range(1000):
    d = np.load(Q2 / "null" / f"n{i:04d}.npz")
    for k in keys:
        vals[k][i] = float(d[k][0])
res = {}
for k in keys:
    t = float(np.quantile(vals[k][:500], 0.95))
    x = int(np.sum(vals[k][500:] > t))
    e = thr_ex["fwer_validation_sensor"][k]
    res[k] = {"threshold": t, "n_exceed": x, "fwer": x / 500, "ci95": cp(x, 500),
              "match": bool(t == thr_ex["thresholds_sensor"][k] and x == e["n_exceed"] and np.allclose(cp(x, 500), e["ci95_clopper_pearson"], rtol=1e-9, atol=0))}
ex = {}
with gzip.open(Q2 / "results" / "outcomes.jsonl.gz", "rt") as fh:
    for line in fh:
        r = json.loads(line)
        if r["key"] == "sensor":
            ex[(r["cell_key"], r["r"])] = r
summ = json.loads((Q2 / "results" / "summary.json").read_text())["sensor"]
n_cmp = n_bad = 0
tally = {}
for cell_dir in sorted((Q2 / "runs").iterdir()):
    for f in sorted(cell_dir.glob("r*.npz")):
        r = int(f.stem[1:])
        d = np.load(f)
        e = ex[(cell_dir.name, r)]
        for k in keys:
            v = float(d[k][0])
            det = v > res[k]["threshold"]
            n_cmp += 1
            n_bad += int(det != e["detections"][k] or abs(v - e["values"][k]) > 1e-9 * max(1.0, abs(v)))
            c = tally.setdefault(k, {}).setdefault(cell_dir.name, {"n": 0, "n_detected": 0})
            c["n"] += 1
            c["n_detected"] += int(det)
n_sum = sum(1 for k in summ for c in summ[k])
n_sum_bad = sum(int(tally[k][c] != summ[k][c]) for k in summ for c in summ[k])
out = {"what": "sensor-arm thresholds, realised FWER (ungated) and detections, own code", "keys": keys, "keys_in_null_file": keys_in_file,
       "per_key": res, "n_keys_match": sum(v["match"] for v in res.values()),
       "detections": {"n_compared": n_cmp, "n_mismatch": n_bad, "summary_cells_compared": n_sum, "summary_cells_mismatch": n_sum_bad},
       "provenance": {"script": __file__, "script_md5": md5(__file__), "start_utc": t0, "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "inputs_md5": {str(Q2 / "results" / f): md5(Q2 / "results" / f) for f in ("thresholds.json", "outcomes.jsonl.gz", "summary.json")},
                      "numpy": np.__version__}}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("sensor keys", len(keys), "match", out["n_keys_match"], "detections", n_cmp, "mismatch", n_bad, "summary cells", n_sum, "mismatch", n_sum_bad)
print({k: (v["n_exceed"], v["fwer"]) for k, v in res.items()})
