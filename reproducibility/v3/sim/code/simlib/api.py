"""Stable public API of the W-B generator (consumers: W-C C8 and any later re-use). Frozen with the G2 freeze; any
change needs a DEVIATIONS.md entry and a new freeze.

Import (read-only use; these functions write no file; importing simlib only mkdirs the existing sim/ folders):

    import sys
    sys.path.insert(0, "/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3/sim/code")
    from simlib import api

    hm = api.load_head_model("E9", "meg")             # cached head model (MEG: 11 subjects, EEG: 6; api.subjects(mod))
    z, meta, patch_act = api.simulate(hm, "meg", site="HG", radius_mm=15.0, code="mixed", level="E2",
                                      seed_parts=("wc_c8", "E9", 0))
    x = api.sensor_data(hm, z)                        # (n_channels, n_reps, 64) physical units; channels hm["ch_names"]
    y = api.source_data(hm, z, "MNE")                 # (n_sources, n_reps, 64) ico4 MNE estimate (scaled; physical=True for Am)

Conventions
- z: (rank, n_reps, 64) float32, whitened sensor space of the existing shrunk noise covariance (rank = SSS rank for MEG,
  62 for EEG); trial order rep-major (trial t = rep * 64 + c). Sensor noise ~ N(0, I) in this space; brain background =
  500 random generation-space dipoles, N(0, sigma_bg^2) per trial; signal = generation forward (ico5, jittered
  transform) x patch activity of the chosen code. See DESIGN_SIM.md section 1.
- level: "E1" / "E2" / "E3" use the frozen total patch source RMS Q (results/snr_levels.json, nAm); "S2" uses Q_E2 and
  rescales each subject to the frozen single-trial whitened SNR of the modality.
- Seeds: rng = numpy default_rng([20261204, crc32("|".join(seed_parts))]) (simlib.common.rng_for). W-B's own streams
  start with "signal", "null", "two_source", "pilot_signal", ...; a consumer must start seed_parts with its own tag
  (e.g. "wc_c8") so its draws are independent of W-B's. The same seed_parts always give the same data.
- Draw order inside one call (fixed): code matrices -> background locations -> background amplitudes -> sensor noise.
- meta: snr_db (single-trial whitened SNR), sig_power, noise_power, bg_power, rank, Q_effective, scale, seed.
"""
import json

import numpy as np

from .common import CFG, CACHE, RESULTS, rng_for
from . import generator as gen

API_VERSION = "1.0 (G1 round 2)"


def subjects(mod):
    """Head models of the virtual group for 'meg' or 'eeg' (B0 inventory)."""
    return list(json.loads((RESULTS / "B0_inventory.json").read_text())["virtual_groups"][mod])


def load_head_model(sub, mod):
    """Cached per-head-model arrays (dict of numpy arrays; treat as read-only) plus 'subject', 'modality' and
    'kernel_scale' (median row norm each cached kernel was divided by; from cache/hm_<sub>_<mod>.json)."""
    d = np.load(CACHE / f"hm_{sub}_{mod}.npz")
    hm = {k: d[k] for k in d.files}
    qc = json.loads((CACHE / f"hm_{sub}_{mod}.json").read_text())
    hm.update(subject=sub, modality=mod, kernel_scale=dict(qc["kernel_scale"]))
    return hm


def design():
    """Frozen design: features f (64 x 8), true model RDM (pdist order), misspecified features, seeds."""
    f, fseed = gen.features()
    fm, mseed = gen.misspec_features(f)
    return {"f": f, "rdm": gen.model_rdm(f), "f_misspec": fm, "rdm_misspec": gen.model_rdm(fm),
            "features_seed": fseed, "misspec_seed": mseed}


def levels():
    """Frozen amplitude levels (results/snr_levels.json)."""
    return json.loads((RESULTS / "snr_levels.json").read_text())


def sigma_bg():
    return float(np.load(CACHE / "group.npz")["sigma_bg_nAm"][0])


def simulate(hm, mod, site, radius_mm, code, level="E2", n_reps=None, seed_parts=("api",), Q_nAm=None):
    """One subject's trials for one patch / code at a frozen level (or at an explicit Q_nAm, if given).
    Returns z (rank, n_reps, 64) float32, meta (dict, includes the seed) and the noise-free patch activity."""
    lv = levels()
    snr_target = None
    if Q_nAm is None:
        if level == "S2":
            Q_nAm = float(lv["Q_nAm"]["E2"])
            snr_target = float(lv["S2_snr_db"][mod])
        else:
            Q_nAm = float(lv["Q_nAm"][level])
    f, _ = gen.features()
    rng, seed = rng_for(*[str(p) for p in seed_parts])
    sources = [{"patch": hm[f"patch_{site}_{int(radius_mm)}_gen"], "code": code, "Q": float(Q_nAm)}]
    z, meta, patch_act = gen.simulate_subject(hm, f, sigma_bg(), n_reps or CFG["design"]["n_reps_main"], sources, rng,
                                              snr_target_db=snr_target)
    meta["seed"] = seed
    meta["api_version"] = API_VERSION
    return z, meta, patch_act


def sensor_data(hm, z):
    """Whitened trials -> channel space (pinv of the whitener; physical units), shape (n_channels, n_reps, C)."""
    r, R, C = z.shape
    return (hm["Bp"].astype(np.float64) @ z.reshape(r, R * C)).reshape(-1, R, C)


def source_data(hm, z, kernel="MNE", physical=False):
    """Whitened trials -> ico4 source estimate with a cached kernel (hm['kernel_scale'] lists them: MNE, dSPM, and
    MNE_iso / MNE_emp where built). The cached kernels are divided by their median row norm; physical=True multiplies
    it back (MNE: Am; dSPM: noise-normalised units). Scale-free statistics are unaffected either way."""
    r, R, C = z.shape
    y = (hm[f"Kt_{kernel}"].astype(np.float64) @ z.reshape(r, R * C)).reshape(-1, R, C)
    return y * float(hm["kernel_scale"][kernel]) if physical else y
