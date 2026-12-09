"""validate_copy.py -- EXEC-FIGD v4 (FIG_RULINGS_S0 K1): the copied extractor run on E9 must reproduce the frozen
real/results/C2C6_example_E9.npz exactly (every array np.array_equal, dtype and shape equal; provenance fields
channels, run, playback, segment_story_s equal). Read-only; prints a JSON verdict."""
import json
import sys
import numpy as np

ref_p, new_p = sys.argv[1], sys.argv[2]
ref, new = np.load(ref_p, allow_pickle=False), np.load(new_p, allow_pickle=False)
out = {"ref": ref_p, "new": new_p, "fields": {}, "pass": True}
if sorted(ref.files) != sorted(new.files):
    out["pass"] = False
    out["field_sets_differ"] = [sorted(ref.files), sorted(new.files)]
for k in sorted(set(ref.files) & set(new.files)):
    if k == "provenance_json":
        pr, pn = json.loads(str(ref[k])), json.loads(str(new[k]))
        same = {f: pr.get(f) == pn.get(f) for f in ("channels", "run", "playback", "segment_story_s")}
        out["fields"][k] = same
        out["pass"] &= all(same.values())
        continue
    a, b = ref[k], new[k]
    eq = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    out["fields"][k] = bool(eq)
    out["pass"] &= bool(eq)
print(json.dumps(out, indent=1))
sys.exit(0 if out["pass"] else 1)
