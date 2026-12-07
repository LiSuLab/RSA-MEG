"""Source-space geometry helpers: fsaverage ico4 searchlight neighbourhoods (graph-geodesic),
cluster adjacency, aparc masks, morph matrices, individual ROIs, CTF."""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra


def fsaverage_geometry(cfg, mne):
    """Cached fsaverage ico4 geometry. Returns dict with neighbours (list of index arrays),
    adjacency (sparse V x V), pos_mm, target_ids, aparc masks (per label name, both hemispheres)."""
    R = Path(cfg['root'])
    cache = Path(cfg['real']) / 'cache' / 'fsaverage_ico4_geometry.npz'
    radius = cfg['source']['searchlight_radius_mm']
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        nb = np.split(z['nb_indices'], z['nb_indptr'][1:-1])
        adj = sp.csr_matrix((np.ones(z['adj_indices'].size), z['adj_indices'], z['adj_indptr']), shape=(z['n'], z['n']))
        masks = {k[5:]: z[k] for k in z.files if k.startswith('mask_')}
        return dict(neighbours=nb, adjacency=adj, pos_mm=z['pos_mm'], target_ids=list(z['target_ids']), masks=masks,
                    radius_mm=float(z['radius_mm']))
    src = mne.read_source_spaces(R / cfg['paths']['fsaverage_src'], verbose=False)
    nbs, rows, cols, pos, ids = [], [], [], [], []
    off = 0
    for h, s in zip(('lh', 'rh'), src):
        vno = s['vertno']
        remap = -np.ones(s['np'], dtype=np.int64)
        remap[vno] = np.arange(vno.size)
        tri = remap[s['use_tris']]
        assert np.all(tri >= 0)
        e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
        e = np.unique(np.sort(e, 1), axis=0)
        p = s['rr'][vno] * 1000.0
        w = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        Gr = sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(vno.size, vno.size))
        Dm = dijkstra(Gr, directed=False, limit=radius)
        for i in range(vno.size):
            nbs.append(off + np.flatnonzero(np.isfinite(Dm[i]) & (Dm[i] <= radius)))
        rows.append(off + np.r_[e[:, 0], e[:, 1]])
        cols.append(off + np.r_[e[:, 1], e[:, 0]])
        pos.append(p)
        ids += [f'{h}:{int(v)}' for v in vno]
        off += vno.size
    n = off
    adj = sp.csr_matrix((np.ones(np.concatenate(rows).size), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    labels = {}
    for h in ('lh', 'rh'):
        for lab in mne.read_labels_from_annot('fsaverage', parc='aparc', hemi=h, subjects_dir=R / cfg['paths']['subjects_dir'], verbose=False):
            labels[lab.name] = lab
    masks = {}
    names = set(n_.split('-')[0] for n_ in labels)
    for nm in names:
        m = np.zeros(n, bool)
        for k, (h, s) in enumerate(zip(('lh', 'rh'), src)):
            ln = f'{nm}-{h}'
            if ln in labels:
                m[(0 if k == 0 else src[0]['vertno'].size) + np.flatnonzero(np.isin(s['vertno'], labels[ln].vertices))] = True
        masks[nm] = m
    cortex = np.zeros(n, bool)
    for nm, m in masks.items():
        if nm not in ('unknown', 'corpuscallosum'):
            cortex |= m
    masks['__all__'] = cortex
    indptr = np.r_[0, np.cumsum([len(x) for x in nbs])]
    np.savez(cache, nb_indices=np.concatenate(nbs), nb_indptr=indptr, adj_indices=adj.indices, adj_indptr=adj.indptr, n=n,
             pos_mm=np.vstack(pos), target_ids=np.array(ids), radius_mm=radius, **{f'mask_{k}': v for k, v in masks.items()})
    return fsaverage_geometry(cfg, mne)


def morph_matrix(cfg, subj, source_ids, target_ids):
    """Existing v2 geometry matrix (fsaverage ico4 x native), columns selected by native source id."""
    R = Path(cfg['root'])
    z = np.load(R / cfg['paths']['morph_dir'] / subj / 'geometry_matrix.npz', allow_pickle=True)
    A = sp.csr_matrix((z['A_data'], z['A_indices'], z['A_indptr']), shape=tuple(z['A_shape']))
    sid = [str(s) for s in z['source_ids']]
    tid = [str(s) for s in z['target_ids']]
    assert tid == list(target_ids), 'fsaverage target order differs from searchlight geometry'
    col = {s: i for i, s in enumerate(sid)}
    return A[:, [col[str(s)] for s in source_ids]].tocsr()


def individual_roi_index(cfg, subj, vert_lh, vert_rh, label_names, mne):
    R = Path(cfg['root'])
    labs = {l.name: l for l in mne.read_labels_from_annot(subj, parc='aparc', subjects_dir=R / cfg['paths']['subjects_dir'], verbose=False)}
    idx = []
    for nm in label_names:
        idx.append(np.flatnonzero(np.isin(vert_lh, labs[f'{nm}-lh'].vertices)))
        idx.append(vert_lh.size + np.flatnonzero(np.isin(vert_rh, labs[f'{nm}-rh'].vertices)))
    return np.unique(np.concatenate(idx))


def individual_label_masks(cfg, subj, vert_lh, vert_rh, mne):
    R = Path(cfg['root'])
    out = {}
    for lab in mne.read_labels_from_annot(subj, parc='aparc', subjects_dir=R / cfg['paths']['subjects_dir'], verbose=False):
        nm, h = lab.name.rsplit('-', 1)
        m = out.setdefault(nm, np.zeros(vert_lh.size + vert_rh.size, bool))
        if h == 'lh':
            m[np.flatnonzero(np.isin(vert_lh, lab.vertices))] = True
        else:
            m[vert_lh.size + np.flatnonzero(np.isin(vert_rh, lab.vertices))] = True
    return out


def fixed_gain(fwd_path, ch_names, vert_lh, vert_rh, mne):
    """Surface-normal (fixed, CPS) gain restricted to the operator channel order and vertex set."""
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)
    assert all(np.array_equal(a, b) for a, b in zip([s['vertno'] for s in fwd['src']], [vert_lh, vert_rh]))
    order = [fwd['sol']['row_names'].index(c) for c in ch_names]
    return fwd['sol']['data'][order]


def ctf_fractions(K, G, roi):
    """CTF of an ROI. R = K G (resolution matrix rows for ROI vertices).
    vertex_mean: mean over ROI vertices of sum_{u in ROI} R_vu^2 / sum_u R_vu^2;
    roi_sum: same for the ROI-summed CTF (sum over ROI rows)."""
    Rr = K[roi] @ G  # (n_roi, n_src)
    inside = np.zeros(G.shape[1], bool)
    inside[roi] = True
    e = Rr ** 2
    frac_v = e[:, inside].sum(1) / e.sum(1)
    s = Rr.sum(0) ** 2
    return dict(vertex_mean=float(frac_v.mean()), vertex_median=float(np.median(frac_v)), roi_sum=float(s[inside].sum() / s.sum()),
                n_roi_vertices=int(roi.size))


def ctf_profile(K, G, roi, pos_mm, n_lh, region_masks):
    """FIX-6: where the CTF of an ROI comes from. R = K G (MNE resolution matrix), rows of the ROI.
    Energy fractions (assuming equal-variance independent sources; they depend on source-space density):
      vertex_mean: mean over ROI vertices of the share of that vertex's CTF energy inside a region;
      roi_sum: share of the ROI-summed CTF energy inside a region.
    Regions: region_masks (name -> bool over sources), plus roi, roi_10mm, roi_20mm (Euclidean distance to
    the nearest ROI vertex of the same hemisphere) and the contralateral hemisphere (for the ROI-summed
    CTF: each hemisphere's part of the ROI against the other hemisphere, averaged). vertex_share = the
    region's share of all sources (the chance reference). Returns (profile dict, maps dict)."""
    n = G.shape[1]
    roi = np.asarray(roi)
    hemi = np.arange(n) >= n_lh
    regions = {'roi': np.isin(np.arange(n), roi)}
    for d in (10.0, 20.0):
        m = np.zeros(n, bool)
        for h in (False, True):
            rv = roi[hemi[roi] == h]
            if rv.size == 0:
                continue
            cand = np.flatnonzero(hemi == h)
            dist = np.min(np.linalg.norm(pos_mm[cand][:, None, :] - pos_mm[rv][None, :, :], axis=-1), axis=1)
            m[cand[dist <= d]] = True
        regions[f'roi_{int(d)}mm'] = m
    regions.update(region_masks)
    Rr = K[roi] @ G
    e = Rr ** 2
    ev = e / e.sum(1, keepdims=True)
    s_signed = Rr.sum(0)
    s = s_signed ** 2
    s = s / s.sum()
    prof = {}
    for nm, m in regions.items():
        prof[nm] = dict(vertex_mean=float(ev[:, m].sum(1).mean()), roi_sum=float(s[m].sum()), vertex_share=float(m.mean()), n_vertices=int(m.sum()))
    contra_v = np.array([ev[i, hemi != hemi[v]].sum() for i, v in enumerate(roi)])
    parts = []
    for h in (False, True):
        rv = roi[hemi[roi] == h]
        if rv.size:
            sh = (K[rv] @ G).sum(0) ** 2
            parts.append(float(sh[hemi != h].sum() / sh.sum()))
    prof['contralateral'] = dict(vertex_mean=float(contra_v.mean()), roi_sum=float(np.mean(parts)),
                                 vertex_share=float(np.mean([np.mean(hemi != hemi[v]) for v in roi])),
                                 note='share of CTF energy in the other hemisphere; ROI-summed: per-hemisphere part of the ROI, averaged')
    prof['wording'] = 'energy fraction of the MNE resolution matrix rows, assuming equal-variance independent sources; depends on source-space density; bilateral ROI'
    maps = dict(vertexmean_energy=ev.mean(0), roisum_energy=s, roisum_signed=s_signed)
    return prof, maps
