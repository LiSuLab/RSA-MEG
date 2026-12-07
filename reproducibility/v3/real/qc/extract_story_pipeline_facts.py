import json, hashlib, glob, os, re, datetime, sys
R = '/Users/mickey/Documents/Codex/rsa-soto-2026-10-03'
V = R + '/revision_20261204_v3'
def md5(p): return hashlib.md5(open(p,'rb').read()).hexdigest()
out = {'extracted_utc': datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
       'note': 'Read-only extraction by the orchestrator. Software version of the story-data pipeline and the overlap-correction regularisation chosen per listener and channel type.'}
meta = R + '/venv/lib/python3.13/site-packages/mne-1.10.2.dist-info/METADATA'
ver = [l.split(':',1)[1].strip() for l in open(meta) if l.startswith('Version:')][0]
launch = V + '/real/code/launch.sh'
ll = [(i+1, l.rstrip('\n')) for i,l in enumerate(open(launch)) if 'venv/bin/python' in l and not l.lstrip().startswith('#')]
out['story_pipeline_software'] = {
  'mne_version': ver, 'mne_version_source': meta, 'mne_metadata_md5': md5(meta),
  'interpreter': R + '/venv/bin/python',
  'launcher': launch, 'launcher_md5': md5(launch),
  'launcher_lines_using_venv_python': [{'line': n, 'text': t} for n,t in ll],
  'note': 'The story-data scripts run through launch.sh with the project venv; that venv holds mne 1.10.2. Group provenance records python 3.13.9 and numpy 2.3.3 (group_sensor.json provenance).'}
ov = {}
for p in sorted(glob.glob(V + '/real/cache/E*_epochs_meta.json'), key=lambda s: int(re.search(r'/E(\d+)_', s).group(1))):
    sid = re.search(r'/(E\d+)_', p).group(1)
    d = json.load(open(p))['meta']['overlap']
    ov[sid] = {'source_file': p, 'source_md5': md5(p),
               'by_channel_type': {ch: {'alpha': d[ch]['alpha'], 'lambda_abs': d[ch]['lambda_abs']} for ch in sorted(d)}}
out['overlap_lambda'] = ov
alphas = sorted({v['alpha'] for s in ov.values() for v in s['by_channel_type'].values()})
out['overlap_lambda_summary'] = {'n_listeners': len(ov),
  'n_listener_channel_types': sum(len(s['by_channel_type']) for s in ov.values()),
  'distinct_alpha_values': alphas,
  'alpha_definition': 'alpha is the grid value; lambda_abs = alpha x mean diag(X^T X) (DESIGN_REAL lambda row; overlap.py choose_lambda)'}
dst = V + '/real/qc/story_pipeline_facts.json'
json.dump(out, open(dst, 'w'), indent=1)
print(dst, md5(dst)); print(json.dumps(out['overlap_lambda_summary'])); print(ver, ll)
