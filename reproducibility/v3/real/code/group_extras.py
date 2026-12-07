"""Group-level outputs added by the orchestrator's G1 addendum (pre-specified before stage 2/3 results).
Called from group_real.run_section. Every test goes through stats_real (which refuses non-finite input).

  group_rank_rdm            Fig 5d / Fig 1c: group-mean rank RDM (grad, crossnobis, olc) for every window,
                            the pre-specified peak window, and the example participant's rank RDM
  ctf_maps / ctf_profile    FIX-6: CTF maps on fsaverage (per participant, mean over runs) and CTF shares
  source_regression_section Fig 6a: source-level model-feature regression maps, two-sided cluster test
  sensor_searchlight_section Option B: sensor searchlight (grad; EEG descriptive) + grand-average topographies
  fig3b_section             Fig 3b: per-participant null-standardised effects for every method
  fusion_section            S6: MEG-grad x EEG RDM fusion (window x window), exploratory
"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import model_layer as ml
import rsa_core as rc
import stats_real as st
from common import window_indices_inside, windows


def _stack(data, key):
    subs = [s for s in data if key in data[s]]
    return subs, (np.stack([data[s][key] for s in subs]) if subs else None)


def group_rank_rdm(cfg, z, tag, loader):
    meg = loader(cfg, 'sensor', cfg['cohorts']['meg_sensor'], tag)
    subs, D = _stack(meg, 'olc/grad/rdm_crossnobis')
    if D is None:
        return None
    wins = windows(cfg)
    Rk = np.stack([rc.rank_rows(st.require_finite(D[i], 'rank RDM')) for i in range(len(subs))])  # (N, W, NP)
    G = Rk.mean(0)
    pm = ml.get(cfg)['group_rdm_peak_model']  # v3 plan: A1
    _, A = _stack(meg, f'olc/grad/prho_crossnobis_{pm}')
    rng_ = window_indices_inside(wins, *cfg['group_rdm']['peak_range_ms'])
    gm = st.require_finite(A, f'{pm} time course').mean(0)
    peak = int(rng_[int(np.argmax(gm[rng_]))])
    ex = cfg['example_participant']
    arrays = dict(group_rank_rdm=G.astype(np.float32), peak_window=np.array(peak), subjects=np.array(subs),
                  window_ms=np.array([[w['start_ms'], w['stop_ms']] for w in wins]))
    if ex in subs:
        arrays['example_rank_rdm'] = Rk[subs.index(ex)].astype(np.float32)
    for m in ml.get(cfg)['display_models']:
        arrays[f'model_rdm_{m}'] = z[f'rdm_{m}']
    info = dict(peak_window_index=peak, peak_window_ms=[wins[peak]['start_ms'], wins[peak]['stop_ms']], rule=cfg['group_rdm']['peak_rule'], peak_model=pm,
                n=len(subs), subjects=subs, rdm=cfg['group_rdm']['rdm'], example_participant=ex)
    return arrays, info


def ctf_maps(cfg, megdata):
    """Per-participant CTF maps on fsaverage (mean over the participant's source-eligible runs)."""
    out = {}
    for roi in cfg['source']['rois']:
        for mk in ('vertexmean_energy', 'roisum_energy', 'roisum_signed'):
            key = f'ctf/{roi}/{mk}_fsavg'
            subs, X = _stack({s: {key: d[key].mean(0)} for s, d in megdata.items() if key in d}, key)
            if X is None:
                continue
            st.require_finite(X, key)
            out[f'{roi}__{mk}__per_participant'] = X.astype(np.float32)
            out[f'{roi}__{mk}__mean'] = X.mean(0).astype(np.float32)
            out[f'{roi}__{mk}__subjects'] = np.array(subs)
    return out


def ctf_profile_summary(cfg, tag, subjects):
    d = Path(cfg['real']) / 'results' / 'subjects'
    per = {}
    for s in subjects:
        p = d / f'{s}_megsource{tag}.json'
        if p.exists():
            m = json.loads(p.read_text())['meta']
            if 'ctf_profile' in m:
                per[s] = {r: v['mean_over_runs'] for r, v in m['ctf_profile'].items()}
    if not per:
        return {}
    rois = next(iter(per.values())).keys()
    grp = {}
    for r in rois:
        regs = next(iter(per.values()))[r].keys()
        grp[r] = {reg: {q: dict(mean=float(np.mean([per[s][r][reg][q] for s in per])), min=float(np.min([per[s][r][reg][q] for s in per])),
                                max=float(np.max([per[s][r][reg][q] for s in per]))) for q in ('vertex_mean', 'roi_sum', 'vertex_share')} for reg in regs}
    return dict(per_participant=per, group=grp, n=len(per),
                wording='energy fraction, assuming equal-variance independent sources; depends on source-space density; bilateral ROI; '
                        'compare each share with the region\'s vertex share (chance reference)')


def source_regression_section(cfg, tag, mne, loader):
    import geometry as geo
    wins = windows(cfg)
    g = geo.fsaverage_geometry(cfg, mne)
    meg = loader(cfg, 'megsource', cfg['cohorts']['meg_source'], tag)
    wsel = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    res, maps = {}, {}
    for m in ml.regression_features_names(cfg):  # models with features in the plan (v3: A1, B1)
        subs, X = _stack(meg, f'olc/srcregr/{m}_r')
        if X is None:
            continue
        _, Vd = _stack(meg, 'olc/srcregr/valid')
        valid = Vd.astype(bool).all(0)  # vertices with morphed data in every participant
        # FIX-11 (DV-C11): test r minus each participant's null-mean r (word-type-blocked feature
        # permutations, same folds, C4 windows); cross-validated r is biased below 0 under the null.
        nsubs, Nm = _stack(meg, f'olc/srcregr/{m}_null_mean')
        if Nm is None or nsubs != subs:
            raise FileNotFoundError(f'srcregr {m}: null-mean map missing for {sorted(set(subs) - set(nsubs or []))} '
                                    '(FIX-11, DV-C11): re-run run_source.py --modality meg')
        _, NI = _stack(meg, 'olc/srcregr/null_window_index')
        if X.shape[2] != len(wins) or any(list(ni) != list(wsel) for ni in NI):
            raise ValueError(f'srcregr {m}: null windows {NI.tolist()} or r windows ({X.shape[2]}) do not match the C4 windows {wsel}')
        Xraw = X[:, :, wsel].mean(2)
        Xw = (X[:, :, wsel] - Nm).mean(2)
        Xv = st.require_finite(Xw[:, valid], f'srcregr {m}')
        adj = g['adjacency'][valid][:, valid]
        r = st.cluster_test_graph(Xv, adj, cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
        vi = np.flatnonzero(valid)
        for c in r['clusters']:
            c['nodes'] = vi[c['nodes']].tolist()
        t_full = np.full(valid.size, np.nan)
        t_full[valid] = r.pop('t')
        maps[f'{m}_t'] = t_full
        r.pop('null_max_abs_mass')
        mean_ = np.full(valid.size, np.nan)
        mean_[valid] = Xv.mean(0)  # vertices without morphed data stay NaN
        maps[f'{m}_mean'] = mean_
        raw_ = np.full(valid.size, np.nan)
        raw_[valid] = Xraw[:, valid].mean(0)
        maps[f'{m}_mean_uncorrected_r'] = raw_  # display only; not tested
        maps[f'{m}_per_participant'] = Xw.astype(np.float32)
        maps[f'{m}_subjects'] = np.array(subs)
        maps['valid_all'] = valid
        res[f'{m}/window_{cfg["source"]["c4_window_ms"]}'] = dict(r, subjects=subs, n_vertices_tested=int(valid.sum()), n_vertices_excluded_no_data=int((~valid).sum()),
                                                                  label='Fig 6a: source-level model-feature regression (univariate counterpart of the C4 searchlight)',
                                                                  statistic='per participant: mean over the C4 windows of (cross-validated r minus the participant null-mean r); FIX-11, DEVIATIONS DV-C11',
                                                                  test='two-sided exhaustive sign-flip spatial cluster mass on fsaverage ico4 adjacency, vertices with morphed data in every participant')
    return res, maps


def _align_channels(data, t):
    """Common channels (intersection, in the first participant's order) and their mean positions."""
    subs = [s for s in data if f'ch/{t}' in data[s]]
    if not subs:
        return [], [], None
    common = [c for c in data[subs[0]][f'ch/{t}'] if all(c in set(data[s][f'ch/{t}']) for s in subs)]
    idx = {s: [list(data[s][f'ch/{t}']).index(c) for c in common] for s in subs}
    pos = np.mean([data[s][f'pos_mm/{t}'][idx[s]] for s in subs], 0)
    return subs, common, (idx, pos)


def sensor_searchlight_section(cfg, tag, loader):
    sc = cfg['sensor_searchlight']
    coh = cfg['cohorts']
    wins = windows(cfg)
    res, maps = {}, {}
    for t, cname in (('grad', 'meg_sensor'), ('mag', 'meg_sensor'), ('eeg', 'eeg_sensor')):
        data = loader(cfg, 'sensorextras', coh[cname], tag)
        subs, common, al = _align_channels(data, t)
        if not subs:
            continue
        idx, pos = al
        ev = np.stack([data[s][f'evoked/{t}'][idx[s]] for s in subs])
        st.require_finite(ev, f'evoked {t}')
        maps[f'evoked_grand_average__{t}'] = ev.mean(0)
        maps[f'evoked_per_participant__{t}'] = ev.astype(np.float32)
        for ms in sc['topo_times_ms']:
            maps[f'topo_grand_average__{t}__{ms}ms'] = np.stack([data[s][f'topo/{t}/{ms}ms'][idx[s]] for s in subs]).mean(0)
        maps[f'ch__{t}'] = np.array(common)
        maps[f'pos_mm_mean__{t}'] = pos
        maps[f'subjects__{t}'] = np.array(subs)
        if t not in sc['types'] or len(subs) < 3:
            continue
        sub_w = [int(k) for k in data[subs[0]]['ssl_window_index']]
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        adj = sp.csr_matrix((d <= sc['radius_mm']) & ~np.eye(len(common), dtype=bool))
        for m in sc['models']:  # plan sensor_searchlight_models, each in its own analysis window
            iw = [sub_w.index(k) for k in window_indices_inside(wins, *ml.model_window(cfg, m))]
            hname = ml.hypothesis_of(cfg, m) or 'w{}-{}ms'.format(*ml.model_window(cfg, m))
            X = np.stack([data[s][f'ssl/{t}/{m}'][idx[s]][:, iw].mean(1) for s in subs])
            r = st.cluster_test_graph(X, adj, cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
            maps[f'ssl__{t}__{m}_{hname}__t'] = r.pop('t')
            r.pop('null_max_abs_mass')
            maps[f'ssl__{t}__{m}_{hname}__per_participant'] = X.astype(np.float32)
            maps[f'ssl__{t}__{m}_{hname}__mean'] = X.mean(0)
            res[f'{t}/{m}/{hname}'] = dict(r, subjects=subs, n_channels=len(common), radius_mm=sc['radius_mm'], window_ms=ml.model_window(cfg, m),
                                           role='Option B data display' + ('' if t == 'grad' else '; EEG descriptive'),
                                           test='two-sided exhaustive sign-flip cluster mass over sensors (adjacency = 40 mm neighbourhood)')
    return res, maps


def fig3b_section(cfg, tag, loader):
    res, arrays = {}, {}
    for t, cname in (('grad', 'meg_sensor'), ('eeg', 'eeg_sensor')):
        data = loader(cfg, f'commonmetric_{t}', cfg['cohorts'][cname], tag)
        subs, Z = _stack(data, 'z')
        if Z is None:
            continue
        methods = [str(m) for m in data[subs[0]]['methods']]
        st.require_finite(Z, f'fig3b z {t}')
        _, O = _stack(data, 'observed')
        _, Mu = _stack(data, 'null_mean')
        _, Sd = _stack(data, 'null_sd')
        arrays.update({f'{t}__z': Z, f'{t}__observed': O, f'{t}__null_mean': Mu, f'{t}__null_sd': Sd,
                       f'{t}__subjects': np.array(subs), f'{t}__methods': np.array(methods)})
        ref = {h: methods.index(f'rsa_crossnobis_{m}_{h}') for h, m, _ in ml.hypotheses(cfg)}
        res[t] = dict(subjects=subs, n=len(subs), methods=methods,
                      z_mean=dict(zip(methods, Z.mean(0).tolist())), z_per_participant={m: Z[:, i].tolist() for i, m in enumerate(methods)},
                      z_minus_rsa_crossnobis_same_window={m: (Z[:, i] - Z[:, ref[m.rsplit('_', 1)[1]]]).tolist() for i, m in enumerate(methods)},
                      role='Fig 3b common metric (descriptive); z = (obs - null mean) / null SD per participant',
                      permutation=cfg['fig3b']['permutation'], n_perm=cfg['fig3b']['n_perm'])
    return res, arrays


def fusion_section(cfg, z, tag, loader):
    coh = cfg['cohorts']
    both = [s for s in coh['meg_sensor'] if s in coh['eeg_sensor']]
    data = loader(cfg, 'sensor', both, tag)
    fu = cfg['fusion']
    v, dname = fu['version'], fu['distance']
    subs = [s for s in both if s in data and f'{v}/grad/rdm_{dname}' in data[s] and f'{v}/eeg/rdm_{dname}' in data[s]]
    if len(subs) < 3:
        return dict(n=len(subs), note='fewer than 3 participants with both MEG and EEG'), {}
    ps = ml.stat_for(cfg, z, [])  # frozen rank statistic with the frozen covariates
    W = len(windows(cfg))
    Fp, Fs = [], []
    for s in subs:
        Dg = st.require_finite(np.asarray(data[s][f'{v}/grad/rdm_{dname}'], float), 'fusion grad')
        De = st.require_finite(np.asarray(data[s][f'{v}/eeg/rdm_{dname}'], float), 'fusion eeg')
        for (A, B), out in (((ps.resid_data(Dg), ps.resid_data(De)), Fp), ((rc.rank_rows(Dg), rc.rank_rows(De)), Fs)):
            A0 = A - A.mean(1, keepdims=True)
            B0 = B - B.mean(1, keepdims=True)
            A0 /= np.linalg.norm(A0, axis=1, keepdims=True)
            B0 /= np.linalg.norm(B0, axis=1, keepdims=True)
            out.append(A0 @ B0.T)  # (W meg, W eeg)
    Fp, Fs = np.stack(Fp), np.stack(Fs)
    ii, jj = np.meshgrid(np.arange(W), np.arange(W), indexing='ij')
    node = ii * W + jj
    rows, cols = [], []
    for di, dj in ((1, 0), (0, 1)):
        a = node[:W - di, :W - dj].ravel()
        b = node[di:, dj:].ravel()
        rows += [a, b]
        cols += [b, a]
    adj = sp.csr_matrix((np.ones(sum(x.size for x in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(W * W, W * W))
    res = dict(n=len(subs), subjects=subs, label='S6 MEG-EEG fusion, exploratory', statistic=fu['statistic'], test=fu['test'])
    arrays = dict(subjects=np.array(subs), window_ms=np.array([[w['start_ms'], w['stop_ms']] for w in windows(cfg)]))
    for nm, Fm in (('partial', Fp), ('plain', Fs)):
        r = st.cluster_test_graph(Fm.reshape(len(subs), -1), adj, cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
        arrays[f'{nm}__t'] = np.asarray(r.pop('t')).reshape(W, W)
        r.pop('null_max_abs_mass')
        for c in r['clusters']:
            c['nodes_meg_eeg_window'] = [[int(n // W), int(n % W)] for n in c['nodes']][:200]
            c.pop('nodes')
        arrays[f'{nm}__per_participant'] = Fm.astype(np.float32)
        arrays[f'{nm}__mean'] = Fm.mean(0)
        res[nm] = r
    return res, arrays
