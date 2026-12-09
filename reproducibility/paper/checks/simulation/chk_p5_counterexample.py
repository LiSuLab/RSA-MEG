"""Analytic counterexample (2 source directions): EEG sees only direction 1 (scaled projection of MEG, no information MEG
lacks), c = 2; shared background only in direction 2. Optimal-detector SNR of JOINT exceeds both x2 readouts; with the
background removed it does not."""
import numpy as np
def snr(A, Sb, s, N):
    v = A @ s
    return float(v @ np.linalg.solve(A @ Sb @ A.T + N, v))
AM = np.eye(2); AE = np.sqrt(2.0) * np.array([[1.0, 0.0]])
s = np.array([np.sqrt(0.05), 1.0])
for b2 in (10.0, 0.0):
    Sb = np.diag([0.0, b2])
    J = snr(np.vstack([AM, AE]), Sb, s, np.eye(3)); M2 = snr(AM, Sb, s, 0.5 * np.eye(2)); E2 = snr(AE, Sb, s, 0.5 * np.eye(1))
    print(f"background var dir2 = {b2}: SNR JOINT {J:.4f}  MEG2 {M2:.4f}  EEG2 {E2:.4f}  JOINT>both {J > max(M2, E2)}")
