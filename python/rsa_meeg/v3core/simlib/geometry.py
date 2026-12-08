"""Surface geometry helpers: mesh graphs, geodesic distances, nearest-neighbour morphs."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def mesh_graph(rr_mm, tris):
    """Sparse symmetric graph of a triangulated surface, edge weight = Euclidean edge length (mm)."""
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    w = np.linalg.norm(rr_mm[e[:, 0]] - rr_mm[e[:, 1]], axis=1)
    n = rr_mm.shape[0]
    g = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    return g


def geodesic_from(graph, src_idx, limit=np.inf):
    """Min geodesic distance (mm) from a set of mesh vertices to every mesh vertex."""
    d = dijkstra(graph, directed=False, indices=np.atleast_1d(src_idx), limit=limit, min_only=True)
    return d


def sparse_geodesic_among(graph, verts, limit_mm, chunk=96):
    """Geodesic distances (<= limit) between the given mesh vertices (e.g. ico4 sources),
    returned as a CSR matrix (len(verts) x len(verts)), self-distance stored as 0 (explicit)."""
    verts = np.asarray(verts)
    n = len(verts)
    rows, cols, vals = [], [], []
    for i0 in range(0, n, chunk):
        idx = verts[i0:i0 + chunk]
        D = dijkstra(graph, directed=False, indices=idx, limit=limit_mm)
        Dv = D[:, verts]
        r, c = np.nonzero(np.isfinite(Dv))
        rows.append(r + i0)
        cols.append(c)
        vals.append(Dv[r, c])
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    # store self-distance as a tiny positive number so it survives sparse ops
    vals = np.where(rows == cols, 1e-6, vals)
    return sp.csr_matrix((vals.astype(np.float32), (rows, cols)), shape=(n, n))


def nearest(from_xyz, to_xyz):
    """Index into to_xyz of the nearest point for each row of from_xyz."""
    tree = cKDTree(to_xyz)
    d, i = tree.query(from_xyz, k=1)
    return i, d


def rigid(axis, angle_deg, t_m):
    """4x4 rigid transform: rotation about the origin by angle around axis, then translation t (m)."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    a = np.radians(angle_deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    Rm = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = t_m
    return T


def random_unit(rng):
    v = rng.standard_normal(3)
    return v / np.linalg.norm(v)
