"""Paired MEG/EEG generator for Experiment A (DV-B13).

One call = one head model x one realisation. The source current (code matrices) and the brain background (500 dipole
locations and their per-trial amplitudes) are drawn once and shared by every readout; each readout gets its own
sensor-noise draw. Draw order (frozen): code matrices -> background locations -> background amplitudes -> sensor noise
in `noise_order` (production: MEG #1, EEG #1, MEG #2, EEG #2). With noise_order starting with MEG #1 the MEG data are
bit-identical to the frozen v3 single-modality generator (simlib.generator.simulate_subject) called with the same rng;
the arithmetic below copies that function line by line (QC: run_q2.py qc-identity).
"""
import numpy as np

from q2common import N_COND
from simlib import generator as gen                 # v3, read-only
from simlib.common import CFG                       # v3 config, read-only

PROD_ORDER = ("MEG1", "EEG1", "MEG2", "EEG2")


def simulate_multi(BG, f, sigma_bg, n_reps, sources, rng, noise_order=PROD_ORDER):
    """BG: {"MEG": whitened generation forward (r_M x n_gen, per nAm), "EEG": (r_E x n_gen)}.
    sources: [{"patch": generation-source indices, "code": str, "Q": nAm}] ([] = null).
    Returns z (dict MEG1/EEG1/MEG2/EEG2 -> float32 (r, n_reps, C); MEG2/EEG2 here are the SECOND single readouts),
    zavg (dict MEG2/EEG2 -> float32 average of readouts #1 and #2, computed in float64), meta, patch_act."""
    C = N_COND
    mods = ("MEG", "EEG")
    r = {m: BG[m].shape[0] for m in mods}
    n_gen = BG["MEG"].shape[1]
    assert BG["EEG"].shape[1] == n_gen
    N = n_reps * C
    z_sig = {m: np.zeros((r[m], C)) for m in mods}
    patch_act = []
    for s in sources:
        A = gen.code_matrix(s["code"], len(s["patch"]), rng, f)
        S = (f @ A.T).T
        patch_act.append(S * s["Q"])
        for m in mods:
            z_sig[m] += (BG[m][:, s["patch"]].astype(np.float64) @ S) * s["Q"]
    nbg = CFG["generation"]["n_background_dipoles"]
    idx_bg = rng.choice(n_gen, nbg, replace=False)
    amps = rng.standard_normal((nbg, N)) * sigma_bg
    noise = {}
    for key in noise_order:
        noise[key] = rng.standard_normal((r[key[:3]], N))
    z, zavg, meta = {}, {}, {}
    for m in mods:
        Gb = BG[m][:, idx_bg].astype(np.float64)
        bg_power = sigma_bg ** 2 * float(np.sum(Gb ** 2))
        sig_power = float(np.mean(np.sum(z_sig[m] ** 2, axis=0)))
        x1 = np.tile(z_sig[m], (1, n_reps)) + Gb @ amps + noise[f"{m}1"]       # == v3 simulate_subject arithmetic
        x2 = np.tile(z_sig[m], (1, n_reps)) + Gb @ amps + noise[f"{m}2"]
        z[f"{m}1"] = x1.reshape(r[m], n_reps, C).astype(np.float32)
        z[f"{m}2"] = x2.reshape(r[m], n_reps, C).astype(np.float32)
        zavg[f"{m}2"] = (0.5 * (x1 + x2)).reshape(r[m], n_reps, C).astype(np.float32)
        meta[m] = {"sig_power": sig_power, "bg_power": bg_power, "rank": r[m],
                   "snr_db": 10 * np.log10(sig_power / (r[m] + bg_power)) if sig_power > 0 else -np.inf,
                   "snr_db_x2": 10 * np.log10(sig_power / (0.5 * r[m] + bg_power)) if sig_power > 0 else -np.inf}
    sp_j = meta["MEG"]["sig_power"] + meta["EEG"]["sig_power"]
    np_j = r["MEG"] + r["EEG"] + meta["MEG"]["bg_power"] + meta["EEG"]["bg_power"]
    meta["JOINT"] = {"snr_db": 10 * np.log10(sp_j / np_j) if sp_j > 0 else -np.inf}
    meta["idx_bg_first"] = int(idx_bg[0])
    return z, zavg, meta, patch_act
