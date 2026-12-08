"""TEST data and the cross-language fixture of rsa_meeg 0.3 (synthetic numbers only).

The data come from an integer cubic congruential generator that MATLAB reproduces exactly, so the fixture stores
only the generator parameters and the expected outputs of the Python interface (which runs the byte-identical v3
functions). tests/test_v03_defaults.m recomputes the outputs with the MATLAB functions and compares;
python/tests/test_v03.py checks that the stored fixture equals a fresh computation.

    python v03_fixture.py OUT.json      # write the fixture (python/tests/fixtures/v03_cross_language.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rsa_meeg  # noqa: E402

GEN_P = 1000003                                   # prime modulus; every intermediate stays below 2^53
GEN_COEF = (7919, 104729, 1299709, 12345)
SRC = {"V": 40, "R": 4, "C": 10, "K": 3, "spacing_mm": 2.0, "radius_mm": 5.0, "patch": [10, 20],
       "gain_in": 1.5, "gain_out": 0.3, "off_noise": 0, "off_feat": 100000, "off_mix": 200000}
SEN = {"C": 64, "R": 4, "F": 5, "T": 6, "gain": 0.8, "off_noise": 300000, "off_pat": 400000,
       "masked": [[3, 0], [10, 3], [40, 1]], "windows": [[0, 3], [3, 6]]}


def gen_values(n, offset):
    """TEST values in [-0.5, 0.5) for k = offset .. offset + n - 1 (k < GEN_P): s = k, t = s^2 mod p, u = t s mod p,
    v = (a u + b t + c s + d) mod p, value = v / p - 0.5. The cubic term breaks the lattice of a linear generator,
    so distances computed from these values have no exact ties."""
    p = GEN_P
    a, b, c, d = GEN_COEF
    s = np.arange(offset, offset + n, dtype=np.int64)
    if s.max() >= p:
        raise ValueError("offset + n must stay below GEN_P")
    t = (s * s) % p
    u = (t * s) % p
    v = (a * u + b * t + c * s + d) % p
    return v.astype(np.float64) / p - 0.5


def source_data():
    """Y (V, R, C) float64, model RDM, searchlight (radius 5 mm on a 2-mm chain), neighbourhood lists."""
    s = SRC
    V, R, C, K = s["V"], s["R"], s["C"], s["K"]
    noise = gen_values(V * R * C, s["off_noise"]).reshape(V, R, C)
    f = gen_values(C * K, s["off_feat"]).reshape(C, K)
    A = gen_values(V * K, s["off_mix"]).reshape(V, K)
    gain = np.full(V, s["gain_out"])
    gain[s["patch"][0]:s["patch"][1]] = s["gain_in"]
    Y = noise + (gain[:, None] * (A @ f.T))[:, None, :]
    x = np.arange(V) * s["spacing_mm"]
    rows, cols, vals = [], [], []
    for i in range(V):
        for j in range(V):
            d = abs(x[i] - x[j])
            if d <= 4 * s["spacing_mm"]:
                rows.append(i), cols.append(j), vals.append(1e-6 if i == j else d)
    D = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(V, V))
    sl = rsa_meeg.source.make_searchlight(D, s["radius_mm"])
    nbrs = [sl.A.indices[sl.A.indptr[v]:sl.A.indptr[v + 1]].tolist() for v in range(V)]
    return Y, pdist(f), sl, nbrs


def sensor_data():
    s = SEN
    C, R, F, T = s["C"], s["R"], s["F"], s["T"]
    X = gen_values(C * R * F * T, s["off_noise"]).reshape(C, R, F, T)
    P = gen_values(C * F, s["off_pat"]).reshape(C, F)
    X = X + s["gain"] * P[:, None, :, None]
    mask = np.ones((C, R), bool)
    for c, r in s["masked"]:
        mask[c, r] = False
    wins = [{"i0": a, "i1": b} for a, b in s["windows"]]
    return X, mask, wins


def compute():
    Y, mrdm, sl, nbrs = source_data()
    m1 = rsa_meeg.source.searchlight_rsa(Y, sl, mrdm, modality="meg")
    m2d = rsa_meeg.source.searchlight_rsa(Y, sl, mrdm, modality="eeg", method="M2d")
    X, mask, wins = sensor_data()
    sr = rsa_meeg.sensor.sensor_rdms(X, mask, wins)
    return {
        "source": {"M1": np.asarray(m1["map"], np.float64), "M2d": np.asarray(m2d["map"], np.float64),
                   "U1": np.asarray(m1["U1"], np.float64), "U3": np.asarray(m1["companion"], np.float64)},
        "sensor": {"crossnobis": sr["crossnobis"], "correlation": sr["correlation"],
                   "lw_shrinkage": sr["lw_shrinkage"]},
        "neighbourhoods_1based": [[i + 1 for i in nb] for nb in nbrs],
        "model_rdm": mrdm,
    }


def _r(a):
    return [float(f"{v:.12g}") for v in np.ravel(a)]


def build():
    out = compute()
    return {
        "description": "TEST fixture of rsa_meeg 0.3 (synthetic data from an integer cubic congruential generator; expected outputs of the "
                       "Python interface over the byte-identical v3 functions; 12 significant digits).",
        "generator": {"p": GEN_P, "a": GEN_COEF[0], "b": GEN_COEF[1], "c": GEN_COEF[2], "d": GEN_COEF[3],
                      "value": "s = k; t = s^2 mod p; u = t*s mod p; v = (a*u + b*t + c*s + d) mod p; v / p - 0.5"},
        "source": dict(SRC, index_order="Y[v, r, c] = noise[(v*R + r)*C + c] + gain[v] * (A @ f.T)[v, c]; "
                                        "f (C x K) and A (V x K) row-major from their offsets",
                       neighbourhoods_1based=out["neighbourhoods_1based"], model_rdm=_r(out["model_rdm"]),
                       expected={k: _r(v) for k, v in out["source"].items()}),
        "sensor": dict(SEN, index_order="X[c, r, f, t] = noise[((c*R + r)*F + f)*T + t] + gain * P[c, f]; "
                                        "P (C x F) row-major; masked = [c, r] 0-based; windows = [i0, i1) 0-based",
                       expected={"crossnobis": [_r(w) for w in out["sensor"]["crossnobis"]],
                                 "correlation": [_r(w) for w in out["sensor"]["correlation"]],
                                 "lw_shrinkage": float(f"{out['sensor']['lw_shrinkage']:.12g}")}),
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(), indent=None, separators=(",", ":")) + "\n")
    print("wrote", sys.argv[1])
