# prep_fig1_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/prep_fig1.py (md5 52f56937413112addc83126b15b62b42); substitutions in figures/v4/code_m14/COPIES.json.
"""prep_fig1.py -- EXEC-FIGD v4 stage 1 (2026-12-08). Values for Fig 1b/1c and FigS10 (all NEEDS_KEY, values files).

1. DV-C18 (FIG_RULINGS_S0 K3, S1 m1; fixed before computing): per listener, the word-locked overlap-corrected
   gradiometer pair-RMS field (102 sites x all 161 samples, -200..600 ms; pair RMS = sqrt((g1^2 + g2^2) / 2), the Fig 1d
   definition); Pearson r with the LEAVE-ONE-OUT group mean (the other 11 listeners); the listener with the largest r
   among E1, E9, E10, E11, E13, E18. Variants (reported, not used): signed 204-channel field; 0..600 ms.
   The self-inclusive mean is NOT computed (S1 m1).
2. Fig 1b group curves: gradiometers = per-listener mean over the 102 sites of the pair RMS (fT/cm); magnetometers =
   per-listener RMS over the 102 magnetometers (fT); EEG = per-listener GFP, the SD over the 64 average-referenced
   electrodes (ddof 0, uV). Mean and s.e.m. (SD ddof 1 / sqrt(N)) over listeners.
3. Group-mean H1 gradiometer crossnobis RDM (Fig 1c) and the 12 per-listener H1 RDMs (FigS10): per listener the mean of
   olc__grad__rdm_crossnobis over the H1 windows (group_sensor.json H1_windows), then the mean over the 12 listeners.
Reads only; writes only under $F/panels."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import v4figlib as FL  # noqa: E402

TOPO = FL.REAL / "group" / "sensor_searchlight_and_topo.npz"
GS = FL.GROUP / "group_sensor.json"
EX = FL.REAL / "C2C6_example_E9.npz"
MODELS = FL.V / "real" / "models" / "models_frozen_v2.npz"
SUBJ = FL.REAL / "subjects"
_COH = json.load(open(FL.REAL.parent / "config_real_meg14.json"))["cohorts"]  # m14: DV-C18 rule, read from the cohort
CANDIDATES = [s for s in _COH["meg_sensor"] if s in _COH["eeg_sensor"]]  # m14: listeners with MEG and EEG sensor data
UNITS = {"grad": 1e13, "mag": 1e15, "eeg": 1e6}  # T/m -> fT/cm, T -> fT, V -> uV (unit conversion)
OUT1 = FL.PANELS / "Fig1"
OUTS10 = FL.PANELS / "FigS10"


def pair_rms(ev, names):
    keys, pairs = FL.grad_pairs(names)
    assert len(pairs) == 102 and all(len(p) == 2 for p in pairs)
    return keys, np.sqrt(np.stack([(ev[..., p, :] ** 2).mean(-2) for p in pairs], axis=-2))


def loo_r(X):
    """X (n, ...) -> Pearson r of each listener's flattened field with the mean of the other n-1."""
    n = X.shape[0]
    Xf = X.reshape(n, -1).astype(np.float64)
    tot = Xf.sum(0)
    out = []
    for i in range(n):
        m = (tot - Xf[i]) / (n - 1)
        out.append(float(np.corrcoef(Xf[i], m)[0, 1]))
    return np.array(out)


def main():
    inputs = {}

    def add(p):
        inputs[FL.rel(p)] = FL.md5(p)
        return p

    tz = np.load(add(TOPO), allow_pickle=False)
    gs = json.load(open(add(GS)))
    ex = np.load(add(EX), allow_pickle=False)
    times_ms = np.asarray(ex["times"], float) * 1e3
    assert times_ms.shape == (161,) and abs(times_ms[0] + 200) < 1e-6 and abs(times_ms[-1] - 600) < 1e-6
    subs = [str(s) for s in tz["subjects__grad"]]
    assert subs == [str(s) for s in tz["subjects__mag"]]
    names = [str(c) for c in tz["ch__grad"]]
    evg = np.asarray(tz["evoked_per_participant__grad"], np.float64) * UNITS["grad"]       # (12, 204, 161) fT/cm
    keys, R = pair_rms(evg, names)                                                          # (12, 102, 161)
    # cross-check with chk_fig1d (mean over listeners of pair RMS at 100 ms: range 0.976..7.936 fT/cm)
    i100 = int(np.argmin(np.abs(times_ms - 100.0)))
    rng100 = [float(R[:, :, i100].mean(0).min()), float(R[:, :, i100].mean(0).max())]

    # ---- DV-C18
    ci = [subs.index(s) for s in CANDIDATES]
    r_primary = loo_r(R)
    r_signed = loo_r(evg)
    post = times_ms >= 0
    r_post = loo_r(R[:, :, post])
    res = {}
    for name, r in (("primary_pairRMS_full_epoch_LOO", r_primary), ("variant_signed204_full_epoch_LOO", r_signed),
                    ("variant_pairRMS_0_600ms_LOO", r_post)):
        rc = {s: r[subs.index(s)] for s in CANDIDATES}
        res[name] = {"r_candidates": rc, "winner": max(rc, key=rc.get),
                     "r_all_listeners_for_reference": {s: float(v) for s, v in zip(subs, r)}}
    winner = res["primary_pairRMS_full_epoch_LOO"]["winner"]
    dv = {"what": "DV-C18 example-listener rule (post hoc, illustration only)",
          "definition": "per listener, the word-locked overlap-corrected gradiometer pair-RMS field (102 sites x 161 "
                        "samples, -200..600 ms; pair RMS = sqrt((g1^2+g2^2)/2)); Pearson r of the flattened field with "
                        f"the leave-one-out group mean (the other {len(subs) - 1} listeners); the listener with the largest r among "
                        f"the {len(CANDIDATES)} listeners with MEG and EEG sensor data ({', '.join(CANDIDATES)})",
          "rulings": "FIG_RULINGS_S0 K3 (fixed before computing); FIG_RULINGS_S1 m1 (self-inclusive variant not computed)",
          "candidates": CANDIDATES, "winner": winner, "results": res,
          "winner_changes_under_variant": {k: v["winner"] != winner for k, v in res.items()},
          "n_listeners": len(subs), "subjects_order": subs, "times_ms_first_last": [times_ms[0], times_ms[-1]],
          "check_chk_fig1d_mean_of_rms_range_at_100ms_fT_cm": rng100, "inputs_md5": inputs,
          "code": FL.rel(Path(__file__)), "code_md5": FL.md5(Path(__file__)), "v4figlib_md5": FL.md5(Path(FL.__file__))}

    # ---- Fig 1b group curves
    grad_l = R.mean(1)                                                                       # (12, 161)
    evm = np.asarray(tz["evoked_per_participant__mag"], np.float64) * UNITS["mag"]
    mag_l = np.sqrt((evm ** 2).mean(1))
    eve = np.asarray(tz["evoked_per_participant__eeg"], np.float64) * UNITS["eeg"]
    avg_ref_max = float(np.abs(eve.mean(1)).max())
    eeg_l = eve.std(1, ddof=0)
    subs_e = [str(s) for s in tz["subjects__eeg"]]

    def ms(X):
        return X.mean(0), X.std(0, ddof=1) / np.sqrt(X.shape[0])

    curves = {}
    for k, X, ss, unit in (("grad", grad_l, subs, "fT/cm"), ("mag", mag_l, subs, "fT"), ("eeg", eeg_l, subs_e, "µV")):
        m, s = ms(X)
        curves[k] = {"mean": m, "sem": s, "per_listener": X, "subjects": ss, "n": int(X.shape[0]), "unit": unit}
    curves["grad"]["argmax_ms"] = float(times_ms[int(np.argmax(curves["grad"]["mean"]))])
    vals1b = {"panel": "Fig1b (bottom)", "times_ms": times_ms, "curves": curves,
              "definitions": {"grad": "per listener: mean over the 102 sites of the planar-pair RMS sqrt((g1^2+g2^2)/2) of the "
                                      "word-locked overlap-corrected response; then mean and s.e.m. over listeners",
                              "mag": "per listener: RMS over the 102 magnetometers; mean and s.e.m. over listeners",
                              "eeg": "per listener: GFP = SD over the 64 average-referenced electrodes (ddof 0); mean and "
                                     "s.e.m. over listeners"},
              "eeg_average_reference_max_abs_channel_mean_uV": avg_ref_max,
              "grad_argmax_ms": curves["grad"]["argmax_ms"],
              "inputs_md5": inputs, "code_md5": FL.md5(Path(__file__))}

    # ---- H1 RDMs
    h1 = gs["H1_windows"]
    rdms, rin = [], {}
    for s in subs:
        p = SUBJ / f"{s}_sensor.npz"
        rin[FL.rel(p)] = FL.md5(p)
        z = np.load(p, allow_pickle=False)
        a = np.asarray(z["olc__grad__rdm_crossnobis"], np.float64)
        assert a.shape == (31, 2016)
        rdms.append(a[h1].mean(0))
    rdms = np.stack(rdms)
    e9 = rdms[subs.index("E9")]
    e9_ref = np.asarray(ex["sensor_rdm_grad_crossnobis_H1mean"], np.float64)
    e9_maxdiff = float(np.abs(e9 - e9_ref).max())
    assert e9_maxdiff <= 1e-6 * float(np.abs(e9_ref).max()), e9_maxdiff
    grp = rdms.mean(0)
    mz = np.load(add(MODELS), allow_pickle=False)
    for m in ("A1", "B1"):
        assert np.array_equal(np.asarray(mz[f"rdm_{m}"], np.float64), np.asarray(ex[f"model_rdm_{m}"], np.float64)), m
    OUT1.mkdir(parents=True, exist_ok=True)
    OUTS10.mkdir(parents=True, exist_ok=True)
    np.savez(OUT1 / "fig1c_group_H1_rdm.npz", group_mean_H1_rdm_grad_crossnobis=grp, subjects=np.array(subs),
             h1_windows=np.array(h1))
    np.savez(OUTS10 / "figS10_listener_H1_rdms.npz", listener_H1_rdm_grad_crossnobis=rdms, subjects=np.array(subs),
             h1_windows=np.array(h1))
    rdm_meta = {"what": "H1 gradiometer crossnobis RDMs (olc), mean over H1 windows per listener; group = mean over "
                        "listeners", "h1_windows": h1, "n": len(subs), "subjects": subs,
                "check_E9_equals_C2C6_sensor_rdm_grad_crossnobis_H1mean_maxabsdiff": e9_maxdiff,
                "check_models_A1_B1_equal_C2C6": True, "per_listener_inputs_md5": rin, "inputs_md5": inputs,
                "group_npz": FL.rel(OUT1 / "fig1c_group_H1_rdm.npz"), "group_npz_md5": FL.md5(OUT1 / "fig1c_group_H1_rdm.npz"),
                "listener_npz": FL.rel(OUTS10 / "figS10_listener_H1_rdms.npz"),
                "listener_npz_md5": FL.md5(OUTS10 / "figS10_listener_H1_rdms.npz"), "code_md5": FL.md5(Path(__file__))}
    m1 = FL.save_values(OUT1 / "dvc18_example_listener.json", dv)
    m2 = FL.save_values(OUT1 / "fig1b_group_curves.values.json", vals1b)
    m3 = FL.save_values(OUT1 / "fig1c_rdm.values.json", rdm_meta)
    print(json.dumps({"winner": winner, "primary": res["primary_pairRMS_full_epoch_LOO"]["r_candidates"],
                      "variant_winners": {k: v["winner"] for k, v in res.items()}, "rng100": rng100,
                      "e9_rdm_maxdiff": e9_maxdiff, "avg_ref": avg_ref_max,
                      "argmax_grad": curves["grad"]["argmax_ms"], "md5": [m1, m2, m3]}, default=float))


if __name__ == "__main__":
    main()
