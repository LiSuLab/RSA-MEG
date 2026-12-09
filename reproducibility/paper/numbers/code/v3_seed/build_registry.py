"""Build numbers_registry.json from every file in rsa_v2_experiments/results/.

Registry entry: {"key": "<file>:<path>", "file": ..., "field": ..., "value": float}
Sources:
  * JSON: every numeric leaf (bools skipped). For every numeric list of length
    2..64 (e.g. per-subject values) also mean, sd (ddof=1), median, min, max,
    tagged derived=True.
  * CSV: every numeric cell, field = row<i>[<first-column label>]/<column>.
  * NPZ: numeric arrays with <= 256 elements (every element); for numeric arrays
    with first axis <= 20 (subjects) and <= 512 elements after averaging,
    the mean over axis 0 (derived=True). Object arrays are not loaded
    (allow_pickle=False) and are listed in "skipped".
Tolerances are NOT stored per entry: check_numbers.py applies half a unit in
the last printed digit of the manuscript number (the only defensible rule when
the registry value has more precision than the text).

Taint (audit mode, S-REAL review FIX-1): every entry carries
  taint   None | "typed_constant" | "design_constant"   (TAINT_RULES below)
  caveat  None | text                                    (CAVEAT_RULES below)
A value that matches only tainted entries is evidence of nothing: v2_12 writes
typed constants into its JSON, so a v2 text number "matches" its own typed copy.
check_numbers.py reports such numbers as matched_tainted_only.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402
import numpy as np  # noqa: E402

LIST_STATS_MAXLEN = 64
NPZ_ELEM_MAX = 256
NPZ_SUBJ_AXIS_MAX = 20
NPZ_MEAN_MAX = 512

# (file regex, field regex, taint, reason, INTEGRITY_REMOVALS ids)
TAINT_RULES = [
    (r"^v2_12_reviewer_robustness_controls\.json$", r".*", "typed_constant",
     "v2_12 writes typed constants, synthetic controls and hand-set p values into its JSON "
     "(v2_12 l.31-88, 240-241, 296-299, 323-329, 340-363, 381-388)",
     ["IR059", "IR060", "IR061", "IR062", "IR063", "IR064", "IR065", "IR066", "IR067", "IR068", "IR069"]),
    (r"^v2_08_eeg_spatial_rescue_summary\.json$", r"(^|/)univariate_erp_bonferroni_survival_rate$", "typed_constant",
     "typed 0.0 written into the results JSON (v2_08 l.957)", ["IR072"]),  # lint: quote (describes the typed v2 value)
    (r"^v2_0[12]_.*\.json$", r"(^|/)theoretical_\w+$", "design_constant",  # lint: quote (regex: v2_01/v2_02 file names)
     "theoretical constants of the v2 pattern generator, not results", []),
]
# (file regex, field regex, caveat, ids): values stay usable but carry the caveat
CAVEAT_RULES = [
    (r"^v2_08_", r"(?i)exp8a", "exp8a: oracle-whitened (local whitening estimated from the same background field "
     "that enters the data, v2_08 l.319-324) and unpaired (2x univariate arm built on different data, "
     "l.327-330) simulation", ["IR114", "IR115"]),
]


def taint_of(fname, field):
    for fr, kr, t, why, ids in TAINT_RULES:
        if re.search(fr, fname) and re.search(kr, field):
            return t, why, ids
    return None, None, []


def caveat_of(fname, field):
    for fr, kr, c, ids in CAVEAT_RULES:
        if re.search(fr, fname) and re.search(kr, field):
            return c, ids
    return None, []


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def walk_json(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk_json(v, f"{path}/{k}" if path else str(k), out)
    elif isinstance(obj, list):
        nums = [v for v in obj if _isnum(v)]
        if 2 <= len(obj) <= LIST_STATS_MAXLEN and len(nums) == len(obj):
            a = np.asarray(nums, float)
            for nm, val in (("mean", a.mean()), ("sd", a.std(ddof=1)),
                            ("median", np.median(a)), ("min", a.min()), ("max", a.max())):
                out.append((f"{path}/<{nm}>", float(val), True))
        for i, v in enumerate(obj):
            walk_json(v, f"{path}/{i}", out)
    elif _isnum(obj):
        out.append((path, float(obj), False))


def from_csv(p, out):
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    hdr = rows[0]
    for i, r in enumerate(rows[1:]):
        lab = r[0] if r else ""
        for j, cell in enumerate(r):
            try:
                v = float(cell)
            except ValueError:
                continue
            if math.isfinite(v):
                col = hdr[j] if j < len(hdr) else f"col{j}"
                out.append((f"row{i}[{lab}]/{col}", v, False))


def from_npz(p, out, skipped):
    z = np.load(p, allow_pickle=False)
    for k in z.files:
        try:
            a = z[k]
        except ValueError:
            skipped.append(f"{p.name}:{k} (object array)")
            continue
        if a.dtype.kind not in "fiu":
            continue
        a = np.asarray(a, float)
        if a.size <= NPZ_ELEM_MAX:
            for idx in np.ndindex(a.shape):
                v = a[idx]
                if math.isfinite(v):
                    out.append((f"{k}[{','.join(map(str, idx))}]", float(v), False))
        if a.ndim >= 2 and a.shape[0] <= NPZ_SUBJ_AXIS_MAX and a[0].size <= NPZ_MEAN_MAX:
            m = np.nanmean(a, axis=0)
            for idx in np.ndindex(m.shape):
                v = m[idx]
                if math.isfinite(v):
                    out.append((f"{k}<mean_axis0>[{','.join(map(str, idx))}]", float(v), True))


def main():
    prov = C.Provenance(__file__)
    entries = []
    skipped = []
    for p in sorted(C.RESULTS.iterdir()):
        if p.suffix not in (".json", ".csv", ".npz"):
            continue
        prov.add_input(p)
        out = []
        if p.suffix == ".json":
            with open(p) as f:
                walk_json(json.load(f), "", out)
        elif p.suffix == ".csv":
            from_csv(p, out)
        else:
            from_npz(p, out, skipped)
        for field, v, derived in out:
            t, _, tids = taint_of(p.name, field)
            cv, cids = caveat_of(p.name, field)
            entries.append({"key": f"{p.name}:{field}", "file": p.name,
                            "field": field, "value": v, "derived": derived,
                            "taint": t, "caveat": cv, "ir_ids": tids + cids})
    reg = {
        "description": "All numeric values in rsa_v2_experiments/results/ (v2 outputs) "
                       "plus simple derived statistics; see build_registry.py docstring.",
        "tolerance_rule": "half a unit in the last printed digit of the manuscript number",
        "taint_rules": [{"file": a, "field": b, "taint": c, "reason": d, "ir_ids": e} for a, b, c, d, e in TAINT_RULES],
        "caveat_rules": [{"file": a, "field": b, "caveat": c, "ir_ids": d} for a, b, c, d in CAVEAT_RULES],
        "n_entries": len(entries),
        "n_by_file": {},
        "skipped": skipped,
        "provenance": prov.block(),
        "entries": entries,
    }
    for e in entries:
        reg["n_by_file"][e["file"]] = reg["n_by_file"].get(e["file"], 0) + 1
    reg["n_tainted"] = {}
    for e in entries:
        if e["taint"]:
            reg["n_tainted"][e["taint"]] = reg["n_tainted"].get(e["taint"], 0) + 1
    reg["n_with_caveat"] = sum(1 for e in entries if e["caveat"])
    C.dump_json(reg, C.OUT / "numbers_registry.json")
    print("entries", len(entries))
    for k, v in reg["n_by_file"].items():
        print(f"  {k}: {v}")
    print("skipped", skipped)
    print("tainted", reg["n_tainted"], "with caveat", reg["n_with_caveat"])


if __name__ == "__main__":
    main()
