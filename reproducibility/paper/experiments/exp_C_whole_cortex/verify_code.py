#!/usr/bin/env python3
"""Pre-launch code check (DV-C16/C17 addendum 1, MINOR-3), called by run_c16.sh and run_e17.sh after the gate file.

The reference is the latest frozen appendix addendum real/q2mod/APPENDIX_DV-C16_C17_addendum<k>.json (else the
appendix itself). Its md5 must equal the one in its .md5 file, and the current md5 of every q2mod code file and of
every v3 code file q2mod uses must equal the md5s it records. Writes nothing. Exit 0 on a match, 1 otherwise.
Usage: verify_code.py
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402


def reference():
    adds = sorted(q2.Q2.glob('APPENDIX_DV-C16_C17_addendum*.json'), key=lambda p: int(re.findall(r'addendum(\d+)\.json$', p.name)[0]))
    return adds[-1] if adds else q2.Q2 / 'APPENDIX_DV-C16_C17.json'


def main():
    ref = reference()
    md5_line = (ref.parent / (ref.name + '.md5')).read_text().split()[0]
    if q2.md5_file(ref) != md5_line:
        print(f'FAIL: {ref.name} md5 differs from its .md5 file')
        return 1
    code = json.loads(ref.read_text())['code']
    own, v3 = q2.code_md5()
    bad = {f: dict(frozen=code['q2mod_code_md5'].get(f), now=own.get(f)) for f in sorted(set(own) | set(code['q2mod_code_md5']))
           if own.get(f) != code['q2mod_code_md5'].get(f)}
    bad.update({f'v3/{f}': dict(frozen=code['v3_code_md5_read_only'].get(f), now=v3.get(f))
                for f in sorted(set(v3) | set(code['v3_code_md5_read_only'])) if v3.get(f) != code['v3_code_md5_read_only'].get(f)})
    if bad:
        print(f'FAIL: code differs from {ref.name} (md5 {md5_line}): {json.dumps(bad)}')
        return 1
    print(f'OK: {len(own)} q2mod and {len(v3)} v3 code files match {ref.name} (md5 {md5_line})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
