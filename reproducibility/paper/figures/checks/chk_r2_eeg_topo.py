"""CHK-FIG round 2: describe the 100-ms grand-average EEG map from my own round-1 values.

Input : data/chk_fig1d_values.npz (my round-1 recomputation from the upstream sensorextras files;
        eeg = grand-average EEG at 100 ms in volts or uV as stored, pos_eeg = mean electrode position, mm, head coords
        x right, y anterior, z up)
Output: json with top-5 positive / negative channels, positions relative to a least-squares sphere centre,
        and value-weighted centroids of the positive and negative parts.
"""
import json
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
z = np.load(src, allow_pickle=False)
v = np.asarray(z["eeg"], float)
ch = [str(c) for c in z["ch_eeg"]]
p = np.asarray(z["pos_eeg"], float)

# least-squares sphere: |p|^2 = 2 p.c + (r^2 - |c|^2)
A = np.c_[2 * p, np.ones(len(p))]
b = (p ** 2).sum(1)
sol, *_ = np.linalg.lstsq(A, b, rcond=None)
c = sol[:3]
r = float(np.sqrt(sol[3] + c @ c))
q = p - c

scale = 1e6 if np.nanmax(np.abs(v)) < 1e-3 else 1.0  # store in uV
vu = v * scale


def row(i):
    return {"ch": ch[i], "value_uV": round(float(vu[i]), 4),
            "x_mm": round(float(q[i, 0]), 1), "y_mm": round(float(q[i, 1]), 1), "z_mm": round(float(q[i, 2]), 1)}


order = np.argsort(vu)
pos_idx = order[::-1][:5]
neg_idx = order[:5]
wp = np.clip(vu, 0, None)
wn = np.clip(-vu, 0, None)
res = {
    "source": src,
    "unit_scale_applied": scale,
    "sphere_centre_mm": [round(float(x), 2) for x in c],
    "sphere_radius_mm": round(r, 2),
    "top5_positive": [row(i) for i in pos_idx],
    "top5_negative": [row(i) for i in neg_idx],
    "positive_weighted_centroid_mm": [round(float(x), 1) for x in (wp @ q) / wp.sum()],
    "negative_weighted_centroid_mm": [round(float(x), 1) for x in (wn @ q) / wn.sum()],
    "n_top5_positive_right_x_gt_0": int((q[pos_idx, 0] > 0).sum()),
    "EEG023": row(ch.index("EEG023")) if "EEG023" in ch else None,
    "EEG002": row(ch.index("EEG002")) if "EEG002" in ch else None,
    "value_range_uV": [round(float(vu.min()), 4), round(float(vu.max()), 4)],
}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
