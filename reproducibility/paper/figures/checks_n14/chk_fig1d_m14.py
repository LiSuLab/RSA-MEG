#!/usr/bin/env python3
# chk_fig1d_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/chk_fig/code/chk_fig1d.py (md5 ae4dcebd1905e24f32db0ea40a85fbd5); substitutions in figures/v4/code_m14/COPIES.json.
"""CHK-FIG: independent recomputation of the Fig 1d group values at 100 ms from the per-listener sources.

Sources (read-only):
  real/cache/<S>_epochs.npz          X_<t>_olc (words x reps x ch x time), mask_meg / mask_eeg, times
  real/results/subjects/<S>_sensorextras.npz   per-listener evoked (as written by sensor_extras.py)
Compares with the MATLAB stage outputs (work/fig1d_values.mat, out/fig1d_proto.json).
Writes $V/figures/chk_fig/out/chk_fig1d.json
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
M = V / "figures" / "matlab_v4"
OUT = V / "figures" / "chk_fig" / "out_m14"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pairs(ch):
    ch = [str(c) for c in ch]
    stems = []
    for c in ch:
        if c[:-1] not in stems:
            stems.append(c[:-1])
    p1 = np.array([ch.index(s + "2") for s in stems])
    p2 = np.array([ch.index(s + "3") for s in stems])
    return stems, p1, p2


def mstruct(x):
    """matlab struct (loadmat squeeze_me) -> dict"""
    if isinstance(x, np.ndarray) and x.dtype.names:
        x = x.item() if x.size == 1 else x
    if hasattr(x, "_fieldnames"):
        return {k: getattr(x, k) for k in x._fieldnames}
    if isinstance(x, np.void) or (isinstance(x, np.ndarray) and x.dtype.names):
        return {k: x[k] for k in x.dtype.names}
    return x


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cfg = json.loads((V / "real_meg14/config_real_meg14.json").read_text())
    coh = cfg["cohorts"]
    res = {"cohort_meg": coh["meg_sensor"], "cohort_eeg": coh["eeg_sensor"]}
    inputs = {}
    per = {}
    times_ref = None
    for t, subs in (("grad", coh["meg_sensor"]), ("mag", coh["meg_sensor"]), ("eeg", coh["eeg_sensor"])):
        evs, chs, poss = [], [], []
        dev_epoch_vs_extras = []
        for s in subs:
            ep = V / "real_meg14/cache" / f"{s}_epochs.npz"
            ex = V / "real_meg14/results/subjects" / f"{s}_sensorextras.npz"
            inputs[f"{s}_epochs"] = str(ep)
            inputs[f"{s}_sensorextras"] = str(ex)
            E = np.load(ep, allow_pickle=False)
            X = E[f"X_{t}_olc"]
            mask = E["mask_meg"] if t != "eeg" else E["mask_eeg"]
            times = np.asarray(E["times"], float)
            if times_ref is None:
                times_ref = times
            assert np.array_equal(times, times_ref), s
            m = mask.astype(np.float64)
            ev = np.einsum("cr,crft->ft", m, X.astype(np.float64)) / m.sum()   # my own evoked (float64)
            Z = np.load(ex, allow_pickle=False)
            ev_x = np.asarray(Z[f"evoked__{t}"], float)
            ch_e = [str(c) for c in E[f"ch_{t}"]]
            ch_x = [str(c) for c in Z[f"ch__{t}"]]
            assert ch_e == ch_x, (s, t)
            dev_epoch_vs_extras.append(float(np.max(np.abs(ev - ev_x)) / np.max(np.abs(ev))))
            evs.append(ev)
            chs.append(ch_e)
            poss.append(np.asarray(Z[f"pos_mm__{t}"], float))
            per.setdefault(s, {})[f"n_epochs_used_{t}"] = int(mask.sum())
            per[s][f"mask_shape_{t}"] = list(mask.shape)
            del X, E
        same_order = all(c == chs[0] for c in chs)
        res[f"{t}_channel_lists_identical_across_listeners"] = same_order
        assert same_order
        ev = np.stack(evs)                       # listeners x ch x time
        res[f"{t}_N"] = len(subs)
        res[f"{t}_max_rel_diff_my_evoked_vs_sensorextras"] = max(dev_epoch_vs_extras)
        per_t = {"ev": ev, "ch": chs[0], "pos": np.mean(poss, 0), "pos_sd_mm": float(np.max(np.std(poss, 0)))}
        per[t] = per_t
    times = times_ref
    i100 = int(np.argmin(np.abs(times - 0.100)))
    sf = 1.0 / np.median(np.diff(times))
    res["sfreq_hz"] = float(sf)
    res["i100_0based"] = i100
    res["t_at_i100_s"] = float(times[i100])
    res["times_first_last_s"] = [float(times[0]), float(times[-1])]
    # group values at 100 ms (my own)
    g = per["grad"]
    stems, p1, p2 = pairs(g["ch"])
    res["n_grad_sites"] = len(stems)
    ev_g = g["ev"]
    ga_g = ev_g.mean(0)
    rms_of_ga = np.sqrt((ga_g[p1, i100] ** 2 + ga_g[p2, i100] ** 2) / 2) * 1e13           # fT/cm
    rms_pp = np.sqrt((ev_g[:, p1, :] ** 2 + ev_g[:, p2, :] ** 2) / 2) * 1e13               # listeners x sites x time
    mean_of_rms = rms_pp[:, :, i100].mean(0)
    mag = per["mag"]["ev"].mean(0)[:, i100] * 1e15
    eeg = per["eeg"]["ev"].mean(0)[:, i100] * 1e6
    res["eeg_average_reference_check_max_abs_channel_mean_uV_over_time"] = float(np.max(np.abs(per["eeg"]["ev"].mean(1))) * 1e6)
    res["grad_rms_of_ga_range_fT_cm"] = [float(rms_of_ga.min()), float(rms_of_ga.max())]
    res["grad_mean_of_rms_range_fT_cm"] = [float(mean_of_rms.min()), float(mean_of_rms.max())]
    res["mag_range_fT"] = [float(mag.min()), float(mag.max())]
    res["eeg_range_uV"] = [float(eeg.min()), float(eeg.max())]
    res["corr_rms_of_ga_vs_mean_of_rms"] = float(np.corrcoef(rms_of_ga, mean_of_rms)[0, 1])
    res["grad_argmax_site_rms_of_ga"] = stems[int(np.argmax(rms_of_ga))]
    res["grad_argmax_site_mean_of_rms"] = stems[int(np.argmax(mean_of_rms))]
    # GFP peak latencies (50-200 ms) for both gradiometer definitions
    tms = times * 1000
    w = (tms >= 50) & (tms <= 200)
    gfp_ga = np.sqrt(np.mean(((ga_g[p1] ** 2 + ga_g[p2] ** 2) / 2), 0))
    gfp_mr = np.sqrt(np.mean(rms_pp.mean(0) ** 2, 0))
    res["gfp_peak_ms_rms_of_ga"] = float(tms[w][np.argmax(gfp_ga[w])])
    res["gfp_peak_ms_mean_of_rms"] = float(tms[w][np.argmax(gfp_mr[w])])
    gfp_204 = np.sqrt(np.mean(ga_g ** 2, 0))
    res["gfp_peak_ms_grad204_of_ga"] = float(tms[w][np.argmax(gfp_204[w])])
    # left/right summary (device x of site position)
    xs = per["grad"]["pos"][p1, 0]
    res["mean_of_rms_left_vs_right_mean_fT_cm"] = [float(mean_of_rms[xs < -1].mean()), float(mean_of_rms[xs > 1].mean())]
    res["rms_of_ga_left_vs_right_mean_fT_cm"] = [float(rms_of_ga[xs < -1].mean()), float(rms_of_ga[xs > 1].mean())]
    # compare with the MATLAB stage
    fv = M / "work_m14/fig1d_values.mat"
    inputs["matlab_fig1d_values"] = str(fv)
    D = sio.loadmat(fv, squeeze_me=True, struct_as_record=False)
    vals = D["vals"]
    cmp = {}
    def get(o, k):
        return getattr(o, k)
    for key, mine, mine_ch in (("grad", mean_of_rms, stems), ("mag", mag, per["mag"]["ch"]), ("eeg", eeg, per["eeg"]["ch"]),
                               ("grad_variant_rms_of_grand_average", rms_of_ga, stems)):
        o = get(vals, key)
        v = np.asarray(get(o, "values"), float).ravel()
        lab = [str(x) for x in np.atleast_1d(get(o, "label"))]
        assert lab == list(mine_ch), (key, lab[:3], list(mine_ch)[:3])
        clim = np.asarray(get(o, "clim"), float).ravel()
        cmp[key] = {"n": int(v.size), "max_abs_diff": float(np.max(np.abs(v - mine))),
                    "max_rel_diff": float(np.max(np.abs(v - mine)) / np.max(np.abs(mine))),
                    "matlab_clim": clim.tolist(),
                    "expected_clim": ([0.0, float(mine.max())] if key.startswith("grad") else [-float(np.max(np.abs(mine))), float(np.max(np.abs(mine)))]),
                    "grid_range": np.asarray(get(o, "grid_range"), float).ravel().tolist(),
                    "data_range_mine": [float(mine.min()), float(mine.max())]}
        cmp[key]["clim_rel_diff"] = float(np.max(np.abs(np.array(cmp[key]["expected_clim"]) - clim)) / np.max(np.abs(clim)))
        cmp[key]["grid_within_data_range"] = bool(cmp[key]["grid_range"][0] >= mine.min() - 1e-9 * abs(mine).max()
                                                  and cmp[key]["grid_range"][1] <= mine.max() + 1e-9 * abs(mine).max())
        # does the variant's values equal rms_of_ga (i.e. wrong definition)?
        if key == "grad_variant_mean_of_listener_rms":
            cmp[key]["max_abs_diff_vs_rms_of_ga"] = float(np.max(np.abs(v - rms_of_ga)))
    res["matlab_compare"] = cmp
    J = json.loads((M / "out_m14/fig1d_proto.json").read_text())
    res["fig1d_json_colour_limits"] = J.get("colour_limits")
    res["fig1d_json_definitions"] = J.get("definitions")
    # positions
    res["grad_pos_sd_across_listeners_mm"] = per["grad"]["pos_sd_mm"]
    res["eeg_pos_sd_across_listeners_mm_max"] = per["eeg"]["pos_sd_mm"]
    res["per_listener"] = {k: v for k, v in per.items() if k.startswith("E")}
    np.savez(OUT / "chk_fig1d_values.npz", rms_of_ga=rms_of_ga, mean_of_rms=mean_of_rms, mag=mag, eeg=eeg,
             stems=np.array(stems), ch_mag=np.array(per["mag"]["ch"]), ch_eeg=np.array(per["eeg"]["ch"]),
             pos_grad_site=per["grad"]["pos"][p1], pos_mag=per["mag"]["pos"], pos_eeg=per["eeg"]["pos"], times=times)
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": md5(code), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "inputs_md5": {k: md5(p) for k, p in inputs.items()}}
    (OUT / "chk_fig1d.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_listener", "provenance", "fig1d_json_definitions")}, indent=1, default=str))


if __name__ == "__main__":
    main()
