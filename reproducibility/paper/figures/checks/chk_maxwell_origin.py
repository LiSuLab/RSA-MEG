#!/usr/bin/env python3
"""CHK-FIG: is the Maxwell (SSS) expansion origin the same for all runs of a listener? Reads chk_maxwell.json
(proc_history sss_origin, head frame). Usage: python3 chk_maxwell_origin.py <chk_maxwell.json> <out_json>"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1]))["per_listener"]
res = {}
for s, v in d.items():
    o = np.array([r["max_info"][0]["sss_origin_mm"] for r in v["runs"] if r.get("max_info")])
    res[s] = {"n_runs": int(len(o)), "origin_head_frame_mm_run1": [round(float(x), 2) for x in o[0]],
              "within_listener_origin_spread_mm": float(np.max(np.ptp(o, axis=0)))}
res["_all_within_listener_spread_zero"] = all(v["within_listener_origin_spread_mm"] == 0 for k, v in res.items() if not k.startswith("_"))
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(res["_all_within_listener_spread_zero"])
