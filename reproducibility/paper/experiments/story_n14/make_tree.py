#!/usr/bin/env python3
"""make_tree.py -- builds $V/real_meg14 for the E6/E7 MEG extension (PI decision 2026-12-09, lead decision (b)).
EXEC-PIPE. Writes only under $V/real_meg14; the frozen trees ($V/real, $V/real/q2mod) are read, never written.
  * config_real_meg14.json = real/code/config_real.json with three changes, nothing else:
      real -> $V/real_meg14; cohorts.meg_sensor += E6, E7 (numeric order); cluster.exhaustive_max_n 13 -> 14
  * APFS clone copies (cp -c: copy-on-write, a write to the copy never reaches the original) of every frozen input a
    rerun reads: cache/<S>_epochs.npz (+ _meta.json) of the 12 other listeners, results/subjects (all files except
    E6/E7 sensor and sensorextras, which are recomputed), results/theory, results/c8_wb, three group files that no
    rerun section writes (group_c8_wb.json, group_theory_c4.json, theory_c4_maps.npz), models/, and the Exp C
    per-listener files of the 6 earlier fusion listeners plus the frozen channel file.
  * MANIFEST_tree.json: md5 of the frozen config, the new config, and every clone source (checked again after the runs).
Usage: python3 -I -B make_tree.py   (refuses if $V/real_meg14/config_real_meg14.json exists)
"""
import sys
sys.dont_write_bytecode = True
import datetime, hashlib, json, os, subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / 'revision_20261204_v3'
OLD = V / 'real'
NEW = V / 'real_meg14'
ADD = ['E6', 'E7']


def md5(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def clone(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise SystemExit(f'exists: {dst}')
    subprocess.run(['/bin/cp', '-c', '-p', str(src), str(dst)], check=True)


def main():
    cfgp = NEW / 'config_real_meg14.json'
    if cfgp.exists():
        raise SystemExit('tree exists; refusing')
    for d in ('code', 'cache', 'results/subjects', 'results/group', 'logs', 'status', 'qc', 'q2mod/results/c16',
              'q2mod/status', 'q2mod/logs'):
        (NEW / d).mkdir(parents=True, exist_ok=True)
    src_cfg = OLD / 'code' / 'config_real.json'
    cfg = json.loads(src_cfg.read_text())
    old_meg = list(cfg['cohorts']['meg_sensor'])
    assert old_meg == ['E1', 'E2', 'E3', 'E4', 'E9', 'E10', 'E11', 'E13', 'E14', 'E15', 'E17', 'E18'], old_meg
    assert cfg['cluster']['exhaustive_max_n'] == 13 and cfg['real'] == str(OLD)
    cfg['real'] = str(NEW)
    cfg['cohorts']['meg_sensor'] = sorted(old_meg + ADD, key=lambda s: int(s[1:]))
    cfg['cluster']['exhaustive_max_n'] = 14
    cfg['_meg14'] = dict(source_config=str(src_cfg), source_config_md5=md5(src_cfg),
                         changes=['real -> ' + str(NEW), 'cohorts.meg_sensor += E6, E7 (PI decision 2026-12-09)',
                                  'cluster.exhaustive_max_n 13 -> 14 (lead decision (b): exact enumeration of 2^14)'],
                         written_by='real_meg14/code/make_tree.py (EXEC-PIPE)')
    cfgp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n')
    union = sorted(set(cfg['cohorts']['meg_sensor']) | set(cfg['cohorts']['eeg_sensor']), key=lambda s: int(s[1:]))
    pairs = []
    for s in union:
        if s in ADD:
            continue
        for nm in (f'{s}_epochs.npz', f'{s}_epochs_meta.json'):
            pairs.append((OLD / 'cache' / nm, NEW / 'cache' / nm))
    skip = {f'{s}_{k}.{e}' for s in ADD for k in ('sensor', 'sensorextras') for e in ('npz', 'json')}
    for p in sorted((OLD / 'results' / 'subjects').iterdir()):
        if p.is_file() and p.name not in skip:
            pairs.append((p, NEW / 'results' / 'subjects' / p.name))
    for sub in ('theory', 'c8_wb'):
        for p in sorted((OLD / 'results' / sub).rglob('*')):
            if p.is_file():
                pairs.append((p, NEW / 'results' / sub / p.relative_to(OLD / 'results' / sub)))
    for nm in ('group_c8_wb.json', 'group_theory_c4.json', 'theory_c4_maps.npz'):
        pairs.append((OLD / 'results' / 'group' / nm, NEW / 'results' / 'group' / nm))
    for p in sorted((OLD / 'models').rglob('*')):
        if p.is_file():
            pairs.append((p, NEW / 'models' / p.relative_to(OLD / 'models')))
    c16 = OLD / 'q2mod' / 'results' / 'c16'
    for s in ('E1', 'E9', 'E10', 'E11', 'E13', 'E18'):
        for e in ('npz', 'json'):
            pairs.append((c16 / f'{s}_c16.{e}', NEW / 'q2mod' / 'results' / 'c16' / f'{s}_c16.{e}'))
    pairs.append((c16 / 'eeg_fps_channels.json', NEW / 'q2mod' / 'results' / 'c16' / 'eeg_fps_channels.json'))
    for a, b in pairs:
        clone(a, b)
    man = dict(what='real_meg14 tree: clone sources and their md5 (re-checked after the runs: the frozen tree stays unchanged)',
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), script=str(Path(__file__).resolve()),
               script_md5=md5(Path(__file__).resolve()), source_config_md5=md5(src_cfg), config=str(cfgp), config_md5=md5(cfgp),
               meg_sensor=cfg['cohorts']['meg_sensor'],
               clones=[dict(src=str(a), dst=str(b), md5=md5(a)) for a, b in pairs])
    (NEW / 'MANIFEST_tree.json').write_text(json.dumps(man, indent=1) + '\n')
    bad = [c for c in man['clones'] if md5(Path(c['dst'])) != c['md5']]
    print(json.dumps(dict(n_clones=len(pairs), clone_md5_mismatch=len(bad), config_md5=man['config_md5'],
                          meg_sensor=cfg['cohorts']['meg_sensor'])))
    if bad:
        raise SystemExit('clone md5 mismatch')


if __name__ == '__main__':
    main()
