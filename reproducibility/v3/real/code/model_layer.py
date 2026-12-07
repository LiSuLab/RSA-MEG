"""Model layer (orchestrator, 2026-12-04): every model-dependent choice is read from the frozen model file
real/models/MODELS_FROZEN.json -> "analysis_plan", so that a revised model set (if the PI approves one) is
dropped in by a new freeze, with no code edits.

The plan names, for every model: its role (primary / secondary / exploratory), the neural distances it is
evaluated with, its analysis window, sensitivity statistics, and the npz array holding its features. It
also names the rank statistic, the covariates, the mutual-partialling sets, the confirmatory hypotheses
(model, window, sensor, distance, data version, test, alpha), the decoding targets, and the model sets of
C4, C8, the searchlights, the EEG estimation, the data displays and the group-RDM peak rule. The model RDMs
and features themselves are in models_frozen.npz (md5 recorded in the same file).

merge(cfg) is called by common.load_config: it validates the plan against the npz and writes the derived
values into cfg (cfg['rsa'] model lists and covariates, cfg['hypotheses'], cfg['source'] C4 and searchlight
models, cfg['c8'] models and windows, cfg['sensor_searchlight']['models']). config_real.json holds no model
list of its own. The helpers below are the only way the analysis code reaches model names.
"""
import hashlib
import json
import re
from pathlib import Path

ROLES = ('primary', 'secondary', 'exploratory')
DISTANCES = ('crossnobis', 'correlation')
SENSORS = ('grad', 'mag', 'eeg')
VERSIONS = ('olc', 'unc')
SENSITIVITY = ('kendall_tau_a',)
# rank statistics the code implements: name -> rsa_core.PartialSpearman(rank=...)
RANK_STATISTICS = {'partial_spearman': dict(rank=True), 'partial_pearson': dict(rank=False)}
NAME_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_]*$')
HYP_RE = re.compile(r'^[A-Za-z0-9]+$')  # no underscore: method keys end in _<hypothesis>


def _md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def frozen_path(cfg):
    """The frozen model file in force: real/models/MODELS_FROZEN.json, unless the environment variable
    WC_MODELS_FROZEN pins the job to another frozen file (DEVIATIONS DV-C12: G2 stage 2/3 pinned to plan v1)."""
    import os
    env = os.environ.get('WC_MODELS_FROZEN')
    return Path(env) if env else Path(cfg['real']) / 'models' / 'MODELS_FROZEN.json'


def validate(plan, rdm_names, npz_keys):
    """Raise ValueError if the plan refers to anything the frozen npz does not hold, or is inconsistent."""
    err = []
    models = plan['models']
    if not models:
        err.append('no models')
    rs = plan.get('rank_statistic', {}).get('name')
    if rs not in RANK_STATISTICS:
        err.append(f'rank_statistic {rs} not implemented ({sorted(RANK_STATISTICS)})')
    for m, d in models.items():
        if not NAME_RE.match(m):
            err.append(f'model name {m!r} not an identifier')
        if m not in rdm_names:
            err.append(f'model {m}: no RDM in the frozen npz')
        if d.get('role') not in ROLES:
            err.append(f'model {m}: role {d.get("role")} not in {ROLES}')
        nd = d.get('neural_distances', [])
        if not nd or any(x not in DISTANCES for x in nd):
            err.append(f'model {m}: neural_distances {nd} must be a non-empty subset of {DISTANCES}')
        w = d.get('window_ms')
        if not (isinstance(w, list) and len(w) == 2 and w[0] < w[1]):
            err.append(f'model {m}: window_ms must be [lo, hi]')
        f = d.get('regression_features')
        if f is not None and f not in npz_keys:
            err.append(f'model {m}: regression_features {f} not in npz')
        for s in d.get('sensitivity_statistics', []):
            if s not in SENSITIVITY:
                err.append(f'model {m}: unknown sensitivity statistic {s}')
    for c in plan['covariates']:
        if c not in rdm_names:
            err.append(f'covariate {c}: no RDM')
        if c in models:
            err.append(f'covariate {c} is also a model')
    for m, others in plan['mutual_partialling'].items():
        for o in [m] + others:
            if o not in models:
                err.append(f'mutual_partialling: {o} not a model')
    if not plan['hypotheses']:
        err.append('no confirmatory hypothesis')
    for h, d in plan['hypotheses'].items():
        if not HYP_RE.match(h):
            err.append(f'hypothesis name {h!r}: letters and digits only')
        m = d.get('model')
        if m not in models or models[m]['role'] != 'primary':
            err.append(f'hypothesis {h}: model {m} is not a primary model')
            continue
        if d['distance'] not in models[m]['neural_distances']:
            err.append(f'hypothesis {h}: distance {d["distance"]} not evaluated for {m}')
        if d['sensor'] not in SENSORS or d['version'] not in VERSIONS:
            err.append(f'hypothesis {h}: sensor/version {d["sensor"]}/{d["version"]} unknown')
        if list(d['window_ms']) != list(models[m]['window_ms']):
            err.append(f'hypothesis {h}: window {d["window_ms"]} differs from the window of its model {m}')
    hm = [d['model'] for d in plan['hypotheses'].values()]
    if len(set(hm)) != len(hm):
        err.append('two hypotheses test the same model')
    if not 0 < plan['alpha'] < 1:
        err.append('alpha must lie in (0, 1)')
    for k in ('classes', 'continuous'):
        d = plan['decoding'][k]
        if d['npz_key'] not in npz_keys:
            err.append(f'decoding {k}: {d["npz_key"]} not in npz')
        if d['hypothesis'] not in plan['hypotheses']:
            err.append(f'decoding {k}: unknown hypothesis {d["hypothesis"]}')
        if not HYP_RE.match(d['name']):
            err.append(f'decoding {k}: name {d["name"]!r}: letters and digits only')
    for grp in ('c4', 'c8'):
        for m in plan[grp]['models']:
            if m not in models:
                err.append(f'{grp}: {m} not a model')
            elif grp == 'c8' and models[m].get('regression_features') is None:
                err.append(f'c8: model {m} has no features for the generator')
            elif 'crossnobis' not in models[m]['neural_distances']:
                err.append(f'{grp}: model {m} has no crossnobis searchlight')
    for a, b in plan['c4'].get('contrasts', []):
        if a not in plan['c4']['models'] or b not in plan['c4']['models']:
            err.append(f'c4 contrast {a}-{b}: not both C4 models')
    w = plan['c4']['window_ms']
    if not (isinstance(w, list) and len(w) == 2 and w[0] < w[1]):
        err.append('c4 window_ms must be [lo, hi]')
    sl = plan['searchlight']
    for m in sl['crossnobis_only'] + sl['both_distances']:
        if m not in models:
            err.append(f'searchlight: {m} not a model')
    if set(sl['crossnobis_only']) & set(sl['both_distances']):
        err.append('searchlight: a model is listed twice')
    for m in plan['c4']['models'] + plan['c8']['models']:
        if m not in sl['both_distances'] + sl['crossnobis_only']:
            err.append(f'C4/C8 model {m} has no source searchlight')
    for lst in ('eeg_estimation', 'eeg_source_estimation'):
        for m, h in plan[lst]:
            if m not in models or h not in plan['hypotheses']:
                err.append(f'{lst}: ({m}, {h}) invalid')
    for m in plan['display_models'] + plan['sensor_searchlight_models'] + [plan['group_rdm_peak_model']]:
        if m not in models:
            err.append(f'display / sensor-searchlight / peak model {m} not a model')
    for m in plan['sensor_searchlight_models']:
        if m in models and 'crossnobis' not in models[m]['neural_distances']:
            err.append(f'sensor searchlight model {m}: no crossnobis')
    if err:
        raise ValueError('analysis_plan invalid: ' + '; '.join(err))


def merge(cfg):
    """Read MODELS_FROZEN.json -> analysis_plan into cfg. Without a frozen file or plan (e.g. while
    build_models.py writes the first freeze) cfg['analysis_plan'] is None and the model lists are absent,
    so any analysis script fails loudly instead of using a default."""
    p = frozen_path(cfg)
    cfg['analysis_plan'] = None
    if not p.exists():
        return cfg
    fr = json.loads(p.read_text())
    plan = fr.get('analysis_plan')
    if plan is None:
        return cfg
    import numpy as np
    if _md5(fr['models_npz']) != fr['models_npz_md5']:
        raise ValueError('models_frozen.npz md5 differs from MODELS_FROZEN.json')
    z = np.load(fr['models_npz'], allow_pickle=True)
    rdm_names = [k[4:] for k in z.files if k.startswith('rdm_')]
    validate(plan, rdm_names, set(z.files))
    models = plan['models']
    by_role = {r: [m for m in models if models[m]['role'] == r] for r in ROLES}
    rsa = cfg.setdefault('rsa', {})
    rsa.update(primary_models=by_role['primary'], secondary_models=by_role['secondary'], exploratory_models=by_role['exploratory'],
               covariates=list(plan['covariates']), mutual_partialling=plan['mutual_partialling'], rank_statistic=plan['rank_statistic'])
    H = {h: dict(model=d['model'], sensor=d['sensor'], window_ms=list(d['window_ms']), distance=d['distance'], version=d['version'],
                 rule=d.get('rule', ''), sensitivity=models[d['model']].get('sensitivity_statistics', []))
         for h, d in plan['hypotheses'].items()}
    H.update(alpha_bonferroni=plan['alpha'], test=plan['test'])
    cfg['hypotheses'] = H
    src = cfg.setdefault('source', {})
    src.update(c4_models=list(plan['c4']['models']), c4_contrasts=[list(x) for x in plan['c4'].get('contrasts', [])],
               c4_window_ms=list(plan['c4']['window_ms']), searchlight_models_both=list(plan['searchlight']['both_distances']),
               searchlight_exploratory_models=list(plan['searchlight']['crossnobis_only']))
    c8 = cfg.setdefault('c8', {})
    c8.update(models=list(plan['c8']['models']), observed_window_ms={m: list(models[m]['window_ms']) for m in plan['c8']['models']})
    cfg.setdefault('sensor_searchlight', {})['models'] = list(plan['sensor_searchlight_models'])
    cfg['analysis_plan'] = plan
    cfg['analysis_plan_source'] = dict(file=str(p), md5=_md5(p), frozen_utc=fr.get('frozen_utc'),
                                       analysis_plan_frozen_utc=fr.get('analysis_plan_frozen_utc'))
    return cfg


# ---------------------------------------------------------------------------------------------------
# accessors (the analysis code reaches model names only through these)
# ---------------------------------------------------------------------------------------------------
def get(cfg):
    if cfg.get('analysis_plan') is None:
        raise RuntimeError('MODELS_FROZEN.json has no analysis_plan: freeze the models (build_models.py --analysis-plan) first')
    return cfg['analysis_plan']


def models(cfg, role=None):
    p = get(cfg)['models']
    return [m for m in p if role is None or p[m]['role'] == role]


def role(cfg, m):
    return get(cfg)['models'][m]['role']


def model_window(cfg, m):
    return list(get(cfg)['models'][m]['window_ms'])


def hypotheses(cfg):
    """[(name, model, window_ms)] of the confirmatory hypotheses, sorted by name."""
    return [(h, d['model'], list(d['window_ms'])) for h, d in sorted(get(cfg)['hypotheses'].items())]


def hypothesis(cfg, h):
    return get(cfg)['hypotheses'][h]


def h_model(cfg, h):
    return get(cfg)['hypotheses'][h]['model']


def h_window(cfg, h):
    return list(get(cfg)['hypotheses'][h]['window_ms'])


def hypothesis_of(cfg, m):
    """The confirmatory hypothesis whose model is m (or None)."""
    for h, d in sorted(get(cfg)['hypotheses'].items()):
        if d['model'] == m:
            return h
    return None


def with_sensitivity(cfg, stat):
    return [m for m, d in get(cfg)['models'].items() if stat in d.get('sensitivity_statistics', [])]


def window_indices(cfg, wins, window_ms):
    from common import window_indices_inside
    return window_indices_inside(wins, *window_ms)


def make_stat(cfg, model_vecs, cov_vecs):
    """The frozen rank statistic with the given model and covariate vectors."""
    import rsa_core as rc
    name = get(cfg)['rank_statistic']['name']
    return rc.PartialSpearman(model_vecs, cov_vecs, rank=RANK_STATISTICS[name]['rank'])


def stat_for(cfg, z, names, extra_covariates=(), covariates=True):
    covs = ([z[f'rdm_{c}'] for c in get(cfg)['covariates']] if covariates else []) + [z[f'rdm_{c}'] for c in extra_covariates]
    return make_stat(cfg, {m: z[f'rdm_{m}'] for m in names}, covs)


def regression_features(cfg, z, perm=None):
    """name -> (64, k) float feature matrix of every model that names regression_features (plan order)."""
    import numpy as np
    out = {}
    for m, d in get(cfg)['models'].items():
        if d.get('regression_features'):
            a = np.asarray(z[d['regression_features']], float)
            out[m] = a if perm is None else a[perm]
    return out


def decoding_spec(cfg):
    return get(cfg)['decoding']


def decode(cfg, z, Mw, dcfg=None, perm=None):
    """baselines.decode_and_regress with the plan's targets (perm permutes every target, not the folds' groups)."""
    import numpy as np
    import baselines as bl
    d = get(cfg)['decoding']
    cls = np.asarray(z[d['classes']['npz_key']])
    con = np.asarray(z[d['continuous']['npz_key']], float)
    if perm is not None:
        cls, con = cls[perm], con[perm]
    return bl.decode_and_regress(Mw, cls, z['word_type_id'], con, regression_features(cfg, z, perm), dcfg or cfg['decoding'],
                                 names=(d['classes']['name'], d['continuous']['name']))


def decoding_keys(cfg):
    """[(output key of baselines.decode_and_regress, hypothesis whose window it is tested in)]: the continuous
    target, the class target, then the model-feature regressions (models with features and a hypothesis)."""
    p = get(cfg)
    d = p['decoding']
    keys = [(f"{d['continuous']['name']}_ridge_r", d['continuous']['hypothesis']),
            (f"{d['classes']['name']}_bacc_minus_chance", d['classes']['hypothesis'])]
    for h, m, _ in hypotheses(cfg):
        if p['models'][m].get('regression_features'):
            keys.append((f'regr_{m}_r', h))
    return keys


def all_decoding_outputs(cfg):
    """Every output key of decode() (including regressions of models without a hypothesis)."""
    d = get(cfg)['decoding']
    return ([f"{d['classes']['name']}_bacc_minus_chance", f"{d['continuous']['name']}_ridge_r"] +
            [f'regr_{m}_r' for m in regression_features_names(cfg)])


def regression_features_names(cfg):
    return [m for m, d in get(cfg)['models'].items() if d.get('regression_features')]


def common_metric_methods(cfg):
    """Fig 3b methods, [(method name, kind, model or target, hypothesis)], in a fixed order."""
    p = get(cfg)
    H = hypotheses(cfg)
    out = [(f'u1_{h}', 'u1', None, h) for h, _, _ in H] + [(f'F_{h}', 'F', None, h) for h, _, _ in H]
    out += [(f'regr_{m}_{h}', 'regr', m, h) for h, m, _ in H if p['models'][m].get('regression_features')]
    out += [(f'gfp_{m}_{h}', 'gfp', m, h) for h, m, _ in H]
    out += [(f'rsa_crossnobis_{m}_{h}', 'rsa_crossnobis', m, h) for h, m, _ in H]
    out += [(f'rsa_correlation_{m}_{h}', 'rsa_correlation', m, h) for h, m, _ in H]
    d = p['decoding']
    out += [(f"decoding_{d['continuous']['name']}_{d['continuous']['hypothesis']}", 'dec_continuous', d['continuous']['name'], d['continuous']['hypothesis']),
            (f"decoding_{d['classes']['name']}_{d['classes']['hypothesis']}", 'dec_classes', d['classes']['name'], d['classes']['hypothesis'])]
    return out


def describe(cfg):
    """Short provenance record of the plan in force."""
    s = cfg.get('analysis_plan_source') or {}
    return dict(file=s.get('file'), md5=s.get('md5'), analysis_plan_frozen_utc=s.get('analysis_plan_frozen_utc'),
                version=get(cfg).get('version'))
