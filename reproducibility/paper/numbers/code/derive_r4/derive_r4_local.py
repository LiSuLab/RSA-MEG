"""Registry batch R4 (coordinator 2026-12-09): the derived source files that local_integrity/code/r4_spec_v4.json
reads (stdlib only). Each output records the script path + md5, every input path + md5 and the UTC time; a failed
assertion stops the run (a mismatch is a finding to report, never to fix by hand).

  dk_regions_en.json    the English Desikan-Killiany table the label_lookup op reads for the Table S3 peak regions:
                        the 34 regions of the atlas (FreeSurfer aparc), their conventional English names, written here
                        as the English twin of the ruled Chinese table explainer/lib/text_values.py DK_REGIONS (read
                        only: the region set must be the same 34 names), the hemisphere words, and the form for a
                        label that names no region (unlabelled-lh: the English twin of the lead's fix round 9c form).
                        The names are words, not numbers; CHK-PIPE r7 reviews them.
  hubert_segment.json   the post-onset extent of the HuBERT input segment read from the v3 extraction code line by a
                        named pattern (d8_extract_hubert.py, md5 = the script_md5 field of C_hubert_features.json):
                        the cross-check of v3ref.models.hubert.segment_post_onset_s.

Usage: python3 -I -B derive_r4_local.py      writes v4/local_integrity/derived_r4/<NAME>.json"""
import hashlib
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                       # the folder holding v3/ and v4/
OUT = ROOT / "v4" / "local_integrity" / "derived_r4"
TEXT_VALUES = ROOT / "v4" / "explainer" / "lib" / "text_values.py"
HUBERT_JSON = ROOT / "v3" / "results_remote" / "real" / "models" / "d8" / "C_hubert_features.json"
HUBERT_CODE = ROOT / "v3" / "repo_release" / "v3" / "real" / "code" / "d8_extract_hubert.py"

# English names of the 34 Desikan-Killiany regions (Desikan et al. 2006; FreeSurfer aparc), each the English twin of
# the ruled Chinese name in explainer/lib/text_values.py DK_REGIONS (gyrus / lobule / cortex as the Chinese name has it)
DK_EN = OrderedDict([
    ("bankssts", "banks of the superior temporal sulcus"),
    ("caudalanteriorcingulate", "caudal anterior cingulate gyrus"),
    ("caudalmiddlefrontal", "caudal middle frontal gyrus"),
    ("cuneus", "cuneus"),
    ("entorhinal", "entorhinal cortex"),
    ("frontalpole", "frontal pole"),
    ("fusiform", "fusiform gyrus"),
    ("inferiorparietal", "inferior parietal lobule"),
    ("inferiortemporal", "inferior temporal gyrus"),
    ("insula", "insula"),
    ("isthmuscingulate", "isthmus of the cingulate gyrus"),
    ("lateraloccipital", "lateral occipital cortex"),
    ("lateralorbitofrontal", "lateral orbitofrontal cortex"),
    ("lingual", "lingual gyrus"),
    ("medialorbitofrontal", "medial orbitofrontal cortex"),
    ("middletemporal", "middle temporal gyrus"),
    ("paracentral", "paracentral lobule"),
    ("parahippocampal", "parahippocampal gyrus"),
    ("parsopercularis", "pars opercularis of the inferior frontal gyrus"),
    ("parsorbitalis", "pars orbitalis of the inferior frontal gyrus"),
    ("parstriangularis", "pars triangularis of the inferior frontal gyrus"),
    ("pericalcarine", "pericalcarine cortex"),
    ("postcentral", "postcentral gyrus"),
    ("posteriorcingulate", "posterior cingulate gyrus"),
    ("precentral", "precentral gyrus"),
    ("precuneus", "precuneus"),
    ("rostralanteriorcingulate", "rostral anterior cingulate gyrus"),
    ("rostralmiddlefrontal", "rostral middle frontal gyrus"),
    ("superiorfrontal", "superior frontal gyrus"),
    ("superiorparietal", "superior parietal lobule"),
    ("superiortemporal", "superior temporal gyrus"),
    ("supramarginal", "supramarginal gyrus"),
    ("temporalpole", "temporal pole"),
    ("transversetemporal", "transverse temporal gyrus"),
])
LABEL_PATTERN = r"^([a-z]+)-(lh|rh)$"        # the cluster-peak label form (explainer text_values.ATLAS_RE)
HEMI_EN = OrderedDict([("lh", "left"), ("rh", "right")])
NO_REGION = ["unlabelled", "unknown"]         # explainer text_values.NO_REGION
HUBERT_RX = re.compile(r"^\s*b0 = int\(round\(min\(len\(x16\) / 16000, on \+ (\d+(?:\.\d+)?)\) \* 16000\)\)\s*$")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    """Path relative to the folder holding v3/ and v4/ (unresolved first: a copy of the tree may link v3/)."""
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))


def need(c, msg):
    if not c:
        raise SystemExit("derive_r4_local: " + msg)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(name, body, inputs):
    me = Path(__file__).resolve()
    out = OrderedDict(body)
    out["provenance"] = OrderedDict(script=rel(me), script_md5=md5(me), inputs_md5=inputs, utc=utc())
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (name + ".json")
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    print(name + ".json", md5(p))


def dk_regions():
    src = TEXT_VALUES.read_text(encoding="utf-8")
    m = re.search(r"^DK_REGIONS = \{\n(.*?)^\}", src, re.S | re.M)
    need(m, "DK_REGIONS not found in explainer/lib/text_values.py")
    zh = re.findall(r'^\s+"([a-z]+)": \("', m.group(1), re.M)
    need(len(zh) == 34 and len(set(zh)) == 34, f"DK_REGIONS holds {len(zh)} names, not 34")
    need(set(zh) == set(DK_EN), f"region sets differ: {sorted(set(zh) ^ set(DK_EN))}")
    for a in re.findall(r'^NO_REGION = \(([^)]*)\)', src, re.M):
        need(sorted(re.findall(r'"([a-z]+)"', a)) == sorted(NO_REGION), "NO_REGION differs from the explainer's")
    need(re.search(r'^ATLAS_RE = re\.compile\(r"\^\(\[a-z\]\+\)-\(lh\|rh\)\$"\)', src, re.M),
         "the explainer's ATLAS_RE differs from LABEL_PATTERN")
    table = OrderedDict(label_pattern=LABEL_PATTERN, hemisphere=HEMI_EN, format="{hemi} {name}",
                        no_region=OrderedDict(labels=NO_REGION, format="{hemi} hemisphere, outside the atlas regions"),
                        regions=DK_EN)
    write("dk_regions_en", OrderedDict(
        schema="v4-dk-regions-en-1",
        description="English Desikan-Killiany table for label_lookup (Registry batch R4, Table S3 peak regions): "
                    "'right superior temporal gyrus' for superiortemporal-rh; 'left hemisphere, outside the atlas "
                    "regions' for unlabelled-lh. English twin of explainer/lib/text_values.py DK_REGIONS (same 34 "
                    "regions, asserted); names for CHK-PIPE r7 review.",
        twin_of=OrderedDict(file=rel(TEXT_VALUES), md5=md5(TEXT_VALUES), regions_equal=True),
        table=table), {rel(TEXT_VALUES): md5(TEXT_VALUES)})


def hubert_segment():
    rec = json.loads(HUBERT_JSON.read_text(encoding="utf-8"))
    need(md5(HUBERT_CODE) == rec["script_md5"],
         "d8_extract_hubert.py md5 differs from the script_md5 of C_hubert_features.json")
    hits = [(i + 1, HUBERT_RX.match(ln)) for i, ln in enumerate(HUBERT_CODE.read_text(encoding="utf-8").splitlines())]
    hits = [(n, m) for n, m in hits if m]
    need(len(hits) == 1, f"the segment-end code line matches {len(hits)} times")
    line, m = hits[0]
    write("hubert_segment", OrderedDict(
        schema="v4-derived-r4-1",
        description="post-onset extent (s) of the HuBERT input segment, read from the v3 extraction code "
                    "(cross-check of v3ref.models.hubert.segment_post_onset_s, which reads the frozen record's "
                    "segment text)",
        values=OrderedDict(post_onset_s=float(m.group(1))),
        code=OrderedDict(file=rel(HUBERT_CODE), md5=md5(HUBERT_CODE), line=line, pattern=HUBERT_RX.pattern)),
        {rel(HUBERT_CODE): md5(HUBERT_CODE), rel(HUBERT_JSON): md5(HUBERT_JSON)})


def main():
    dk_regions()
    hubert_segment()


if __name__ == "__main__":
    sys.exit(main())
