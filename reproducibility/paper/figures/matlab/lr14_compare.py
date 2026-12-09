"""lr14_compare.py (EXEC-FIG, lead ruling 14): old (backup) vs new outputs of prep_fig1/fig1/fig3/fig4/figS10:
md5 of every file, npz array equality, PNG pixel equality, and the JSON leaves that differ.
Usage: lr14_compare.py <backup dir> <F dir> <out.json>"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

B, F, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, o


res = {}
pairs = [(B / "out" / p.name, F / "out" / p.name) for p in sorted((B / "out").iterdir())]
pairs += [(p, F / "panels" / p.relative_to(B / "panels")) for p in sorted((B / "panels").rglob("*")) if p.is_file()]
for a, b in pairs:
    r = {"old": md5(a), "new": md5(b)}
    r["same"] = r["old"] == r["new"]
    if not r["same"]:
        if a.suffix == ".npz":
            A, Bz = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
            r["arrays_equal"] = sorted(A.files) == sorted(Bz.files) and all(np.array_equal(A[k], Bz[k]) for k in A.files)
        elif a.suffix == ".png":
            r["pixels_equal"] = np.array_equal(np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB")))
            if not r["pixels_equal"]:
                d = np.any(np.asarray(Image.open(a).convert("RGB")) != np.asarray(Image.open(b).convert("RGB")), axis=2)
                rr, cc = np.nonzero(d)
                r["diff_box_px"] = [int(cc.min()), int(rr.min()), int(cc.max()), int(rr.max())] if d.any() else None
                r["n_px_diff"] = int(d.sum())
        elif a.suffix == ".json":
            la, lb = dict(leaves(json.loads(a.read_text()))), dict(leaves(json.loads(b.read_text())))
            r["leaves_differing"] = {k: [la.get(k), lb.get(k)] for k in sorted(set(la) | set(lb)) if la.get(k) != lb.get(k)}
        elif a.suffix == ".pdf":
            ba, bb = a.read_bytes(), b.read_bytes()
            r["size"] = [len(ba), len(bb)]
    res[str(b.relative_to(F))] = r
OUT.write_text(json.dumps(res, indent=1, default=str))
for k, r in res.items():
    extra = {x: r[x] for x in ("arrays_equal", "pixels_equal", "diff_box_px", "n_px_diff", "size") if x in r}
    nl = len(r.get("leaves_differing", {}))
    print(k, "same" if r["same"] else "CHANGED", extra, f"json leaves differing {nl}" if nl else "")
