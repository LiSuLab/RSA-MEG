#!/usr/bin/env python3
"""compare_pkgs_v4.py (EXEC-FIG, stage 1): a package re-run against its backup. Rasters: decoded pixels equal (the PNG
tIME chunk changes the md5); spec.json: equal after removing raster md5s and provenance; values.json: the top-level
fields that differ, after removing raster md5s, spec_md5 and provenance.
Usage: compare_pkgs_v4.py <backup maps folder> <maps folder> <out.json> <pid> [<pid> ...]"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("md5", "provenance", "spec_md5")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main():
    old, new, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {"panels": {}}
    for pid in sys.argv[4:]:
        a, b = old / pid, new / pid
        ra = sorted(p.name for p in (a / "rasters").glob("*.png"))
        rb = sorted(p.name for p in (b / "rasters").glob("*.png"))
        px = {n: bool(np.array_equal(np.asarray(Image.open(a / "rasters" / n)), np.asarray(Image.open(b / "rasters" / n))))
              for n in ra if n in rb}
        sa, sb = json.loads((a / "spec.json").read_text()), json.loads((b / "spec.json").read_text())
        va, vb = json.loads((a / "values.json").read_text()), json.loads((b / "values.json").read_text())
        sva, svb = strip(va), strip(vb)
        res["panels"][pid] = {
            "same_raster_names": ra == rb, "n_rasters": len(rb), "all_pixels_equal": all(px.values()) and ra == rb,
            "spec_equal_except_md5_provenance": strip(sa) == strip(sb),
            "values_fields_differing": sorted(k for k in set(sva) | set(svb) if sva.get(k) != svb.get(k)),
            "spec_md5": md5(b / "spec.json"), "values_md5": md5(b / "values.json"), "readme_md5": md5(b / "README.md")}
        print(pid, res["panels"][pid]["all_pixels_equal"], res["panels"][pid]["spec_equal_except_md5_provenance"],
              res["panels"][pid]["values_fields_differing"])
    res["script_md5"] = md5(__file__)
    outp.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
