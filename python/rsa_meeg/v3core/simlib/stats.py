"""Group inference and outcomes (spec 3.4-3.5) on fsaverage ico-4."""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import t as tdist


def clusters(mask, adj):
    """Connected components of the vertices in mask on adjacency adj. Returns list of index arrays."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    sub = adj[idx][:, idx]
    n, lab = connected_components(sub, directed=False)
    return [idx[lab == k] for k in range(n)]


def edge_list(adj):
    a = sp.triu(adj, k=1).tocoo()
    return a.row.astype(np.int64), a.col.astype(np.int64)


def _cluster_masses(tmap, supra, eu, ev, V):
    keep = supra[eu] & supra[ev]
    g = sp.coo_matrix((np.ones(int(keep.sum())), (eu[keep], ev[keep])), shape=(V, V))
    _, lab = connected_components(g, directed=False)
    lab = np.where(supra, lab, -1)
    sel = lab >= 0
    if not sel.any():
        return lab, np.zeros(0)
    uniq, inv = np.unique(lab[sel], return_inverse=True)
    masses = np.bincount(inv, weights=tmap[sel])
    lab2 = np.full(V, -1)
    lab2[sel] = inv
    return lab2, masses


def signflip_cluster_test(X, adj, edges=None, alpha=0.05, max_exact=13):
    """Exhaustive sign-flip cluster-mass test (one-sided, positive). X (N_sub, V).
    Cluster-forming: one-sample t > t_(1-alpha, N-1). FWER by the max cluster mass over all 2^N flips.
    Returns significant-vertex mask, cluster p-values, observed max mass."""
    N, V = X.shape
    assert N <= max_exact
    eu, ev = edges if edges is not None else edge_list(adj)
    tcrit = tdist.ppf(1 - alpha, N - 1)
    flips = np.array(list(itertools.product([1.0, -1.0], repeat=N)))     # first row = all +1 (observed)
    X64 = X.astype(np.float64)
    ss = np.sum(X64 ** 2, axis=0)
    maxmass = np.zeros(len(flips))
    obs_lab = obs_masses = None
    obs_t = None
    for k, fl in enumerate(flips):
        m = fl @ X64 / N
        var = np.maximum((ss - N * m ** 2) / (N - 1), 1e-30)
        tm = m / np.sqrt(var / N)
        supra = tm > tcrit
        if not supra.any():
            continue
        lab, masses = _cluster_masses(tm, supra, eu, ev, V)
        maxmass[k] = masses.max() if masses.size else 0.0
        if k == 0:
            obs_lab, obs_masses, obs_t = lab, masses, tm
    sig = np.zeros(V, bool)
    pvals = []
    if obs_masses is not None and obs_masses.size:
        for ci, mass in enumerate(obs_masses):
            p = float(np.mean(maxmass >= mass))
            pvals.append(p)
            if p < alpha:
                sig[obs_lab == ci] = True
    return sig, pvals, float(maxmass[0])


def classify(group_map, sig_mask, adj, truth_mask):
    """Four-way cluster outcome. Clusters = connected components of sig_mask; a cluster is true if its peak
    (max of group_map within the cluster) lies in truth_mask."""
    cl = clusters(sig_mask, adj)
    if not cl:
        return "none", 0, 0
    n_true = n_false = 0
    for c in cl:
        pk = c[np.argmax(group_map[c])]
        if truth_mask[pk]:
            n_true += 1
        else:
            n_false += 1
    if n_true and not n_false:
        out = "only_true"
    elif n_true and n_false:
        out = "true_plus_false"
    else:
        out = "only_false"
    return out, n_true, n_false


def ple(group_map, dist_geo, dist_eu, patch_vertices):
    """Peak localisation error: distance from the group-map peak to the nearest true-patch vertex (0 inside)."""
    pk = int(np.argmax(group_map))
    if pk in set(patch_vertices.tolist()):
        return 0.0, 0.0, pk
    return float(dist_geo[pk]), float(dist_eu[pk]), pk


def spatial_dispersion(group_map, sig_mask, xyz, centroid):
    w = group_map[sig_mask]
    if w.size == 0:
        return np.nan
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return np.nan
    d2 = np.sum((xyz[sig_mask] - centroid[None, :]) ** 2, axis=1)
    return float(np.sqrt(np.sum(w * d2) / np.sum(w)))
