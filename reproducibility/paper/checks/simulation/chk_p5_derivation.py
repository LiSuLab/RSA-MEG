"""CHK-SIM check C3: does 'JOINT cannot beat both x2 readouts without complementarity' hold, including a shared
brain background?  Optimal (Fisher / deflection) detection SNR of a planted signal s = A x_s against
noise = A x_b (shared background, covariance Sb) + sensor noise:
    SNR_k = s_k^T Sigma_k^{-1} s_k.
MEG2: A_M, sensor cov I/2.  EEG2: A_E, sensor cov I/2.  JOINT: [A_M; A_E], sensor cov blockdiag(I, I) (independent).
Models of 'no complementarity':
  (a) appendix model: A_E = sqrt(c) Q A_M, Q (r_E x r_M) with orthonormal COLUMNS -> needs r_E >= r_M;
  (b) rank-deficient copy (the simulation has r_E = 62 < r_M = 71-74): A_E = sqrt(c) P A_M, P (r_E x r_M) with
      orthonormal ROWS (EEG sees a scaled projection of what MEG sees: no information MEG lacks);
  (c) general different lead fields (complementarity allowed) as a positive control.
Counts instances with SNR_J > max(SNR_M2, SNR_E2) * (1 + 1e-9).  numpy only.
"""
import json
import sys
import numpy as np

rng = np.random.default_rng(20261207)


def snr(A, Sb, xs, noise_var):
    s = A @ xs
    S = A @ Sb @ A.T + noise_var
    return float(s @ np.linalg.solve(S, s))


def trial(model, n=30, rM=8, rE=None, bg_scale=1.0):
    rE = rE or rM
    AM = rng.standard_normal((rM, n))
    c = float(np.exp(rng.uniform(np.log(0.2), np.log(5))))
    if model == "a":
        Qm, _ = np.linalg.qr(rng.standard_normal((rE, rM)))     # rE x rM, orthonormal columns (rE >= rM)
        AE = np.sqrt(c) * Qm[:, :rM] @ AM
    elif model == "b":
        Qm, _ = np.linalg.qr(rng.standard_normal((rM, rE)))     # rM x rE orthonormal columns -> P = Q^T has orthonormal rows
        AE = np.sqrt(c) * Qm.T @ AM
    else:
        AE = np.sqrt(c) * rng.standard_normal((rE, n))
    Sb = np.diag(rng.uniform(0, 2, n)) * bg_scale
    xs = rng.standard_normal(n) * (rng.random(n) < 0.2)            # sparse 'patch' signal
    if not xs.any():
        xs[0] = 1.0
    AJ = np.vstack([AM, AE])
    sJ = snr(AJ, Sb, xs, np.eye(rM + rE))
    sM2 = snr(AM, Sb, xs, 0.5 * np.eye(rM))
    sE2 = snr(AE, Sb, xs, 0.5 * np.eye(rE))
    return sJ, sM2, sE2, c


out = {}
for model, rM, rE, bgs in [("a", 6, 6, 0.0), ("a", 6, 6, 1.0), ("a", 6, 9, 1.0), ("a", 6, 9, 10.0),
                           ("b", 8, 5, 0.0), ("b", 8, 5, 1.0), ("b", 8, 5, 10.0), ("b", 74, 62, 1.0),
                           ("c", 8, 5, 1.0), ("c", 8, 8, 1.0)]:
    n_tr = 3000 if rM < 20 else 300
    wins, worst = 0, 0.0
    ex = None
    for _ in range(n_tr):
        sJ, sM2, sE2, c = trial(model, n=max(30, rM + 10), rM=rM, rE=rE, bg_scale=bgs)
        m = max(sM2, sE2)
        if sJ > m * (1 + 1e-9):
            wins += 1
            if sJ / m > worst:
                worst, ex = sJ / m, {"c": c, "snr_J": sJ, "snr_M2": sM2, "snr_E2": sE2}
    key = f"model_{model}_rM{rM}_rE{rE}_bg{bgs}"
    out[key] = {"n": n_tr, "n_JOINT_beats_both_x2": wins, "max_ratio_JOINT_over_best_x2": worst, "example": ex}
    print(key, wins, "/", n_tr, "max ratio", round(worst, 4), flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "chk_p5_derivation.json", "w"), indent=1)
