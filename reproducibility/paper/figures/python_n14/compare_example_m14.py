#!/usr/bin/env python3
"""compare_example_m14.py -- EXEC-PIPE 2026-12-09. Validation of the example-participant copy on the N = 14 tree (as
FIG_RULINGS_S0 K1 did on the original tree): the copy run with --subject E9 must reproduce every array of the frozen
N = 14 job output real_meg14/results/C2C6_example_E9.npz exactly (provenance_json excluded: times and paths differ).
Usage: python -I compare_example_m14.py COPY_NPZ FROZEN_NPZ OUT_JSON"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


a, b, out = sys.argv[1:4]
A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
keys = sorted(set(A.files) | set(B.files))
res = {"copy": a, "copy_md5": md5(a), "frozen": b, "frozen_md5": md5(b), "compared": [], "differ": [], "missing": []}
for k in keys:
    if k == "provenance_json":
        continue
    if k not in A.files or k not in B.files:
        res["missing"].append(k)
        continue
    x, y = A[k], B[k]
    eq = x.shape == y.shape and x.dtype == y.dtype and bool(np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"))
    (res["compared"] if eq else res["differ"]).append(k)
pa, pb = json.loads(str(A["provenance_json"])), json.loads(str(B["provenance_json"]))
res["channels_equal"] = pa.get("channels") == pb.get("channels")
res["ok"] = not res["differ"] and not res["missing"] and res["channels_equal"]
res["script"], res["script_md5"], res["utc"] = str(Path(__file__).resolve()), md5(__file__), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
Path(out).write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: res[k] for k in ("ok", "differ", "missing", "channels_equal")}), len(res["compared"]), "arrays equal")
sys.exit(0 if res["ok"] else 1)
