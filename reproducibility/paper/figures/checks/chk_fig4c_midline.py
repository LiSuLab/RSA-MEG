#!/usr/bin/env python3
"""CHK-FIG: left / midline / right split of the Fig 4c cluster sites by mean device x (from chk_fig4c_values.npz).
Usage: python3 chk_fig4c_midline.py <chk_fig4c_values.npz> <out_json>"""
import json, sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=True)
pos, hl, stems = z["pos_site"], z["hl"].astype(bool), [str(s) for s in z["stems"]]
x = pos[:, 0]
scale = 1000.0 if np.nanmax(np.abs(pos)) < 1 else 1.0  # metres -> mm if needed
xmm = x * scale
idx = np.where(hl)[0]
res = {"n_cluster_sites": int(hl.sum()),
       "x_mm_of_cluster_sites": {stems[i]: round(float(xmm[i]), 3) for i in idx},
       "right_x_gt_5mm": [stems[i] for i in idx if xmm[i] > 5],
       "midline_abs_x_le_5mm": [stems[i] for i in idx if abs(xmm[i]) <= 5],
       "left_x_lt_minus5mm": [stems[i] for i in idx if xmm[i] < -5],
       "right_x_gt_0_count": int(sum(xmm[i] > 0 for i in idx))}
res["split_sites_right_mid_left"] = [len(res["right_x_gt_5mm"]), len(res["midline_abs_x_le_5mm"]), len(res["left_x_lt_minus5mm"])]
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "x_mm_of_cluster_sites"}))
print({s: v for s, v in res["x_mm_of_cluster_sites"].items() if abs(v) <= 20})
