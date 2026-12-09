#!/usr/bin/env python3
"""make_m14_copies.py -- EXEC-PIPE (figure owner), E6/E7 MEG extension 2026-12-09. Writes the N = 14 versions of the
v4 figure scripts as COPIES with listed exact substitutions (each asserted to occur the stated number of times). The
originals are not modified. Output: OUT/<name>_m14.py (python) and OUT/COPIES.json (source md5, copy md5, every
substitution). The substitutions only (1) replace N-specific literals (12 / 6 listeners) by values read from the data,
(2) point Exp C at the N = 14 tree, (3) generalise the DV-C18 candidate list to its own rule (listeners with MEG and
EEG sensor data, read from the config), (4) lay out Fig S10 for any number of listeners in two rows, (5) apply the
W-SUPP title renames (Fig S12 facet, Fig S1 panel titles; manner-prototype, coordinator 2026-12-09). Also: the figure-checker copies (chk_fig1d, chk_fig4c, chk_maxwell -> N = 14 tree, out_m14), the MATLAB input
exporter copy (export_inputs_m14.py), the Fig S1 copy (title renames; v3 code untouched) and in-place edits of the
MATLAB clone figures/matlab_v4/code_m14 (paths -> *_m14, registry keys through r5k.m).
Usage (on the Mac Studio): python3 make_m14_copies.py V   (V = revision_20261204_v3)"""
import hashlib
import json
import sys
from pathlib import Path

V = Path(sys.argv[1])
V4C = "figures/v4/code"
C14 = "figures/v4/code_m14"

S = {}
S["prep_fig1.py"] = [
    ('CANDIDATES = ["E1", "E9", "E10", "E11", "E13", "E18"]',
     '_COH = json.load(open(FL.REAL.parent / "config_real_meg14.json"))["cohorts"]  # m14: DV-C18 rule, read from the cohort\n'
     'CANDIDATES = [s for s in _COH["meg_sensor"] if s in _COH["eeg_sensor"]]  # m14: listeners with MEG and EEG sensor data', 1),
    ('"the leave-one-out group mean (the other 11 listeners); the listener with the largest r among "',
     'f"the leave-one-out group mean (the other {len(subs) - 1} listeners); the listener with the largest r among "', 1),
    ('"the 6 listeners with MEG and EEG sensor data (E1, E9, E10, E11, E13, E18)",',
     'f"the {len(CANDIDATES)} listeners with MEG and EEG sensor data ({\', \'.join(CANDIDATES)})",', 1),
    ('"r_all_12_for_reference"', '"r_all_listeners_for_reference"', 1),
    ('    assert curves["grad"]["argmax_ms"] == 100.0, curves["grad"]["argmax_ms"]\n', '', 1),
    ('"assert_grad_argmax_ms_equals_key_chk.fig.fig1d.gfp_peak_ms.mean_of_rms": 100.0,',
     '"grad_argmax_ms": curves["grad"]["argmax_ms"],', 1),
]
S["fig1.py"] = [
    ('"6 dual-system listeners)")', 'f"{len(dv[\'candidates\'])} dual-system listeners)")', 1),
    ('F.key("b", "100 ms", pk, "chk.fig.fig1d.gfp_peak_ms.mean_of_rms")',
     'F.key("b", f"{pk:g} ms", pk, "chk.fig.fig1d.gfp_peak_ms.mean_of_rms")', 1),
    ('derivation="per listener mean of olc__grad__rdm_crossnobis over H1 windows, then mean over the 12 listeners")',
     'derivation=f"per listener mean of olc__grad__rdm_crossnobis over H1 windows, then mean over the {N} listeners")', 1),
]
S["fig3.py"] = [
    ('C16 = FL.V / "real" / "q2mod" / "results" / "c16" / "group_c16.json"',
     'C16 = FL.V / "real_meg14" / "q2mod" / "results" / "c16" / "group_c16.json"  # m14: Exp C at N = 8', 1),
    ('assert len(pl) == len(subs) == 6', 'assert len(pl) == len(subs) == len(set(subs))', 1),
    ('F.key("d", "N = 6", len(pl), f"expC.fusion.{a}.N")', 'F.key("d", f"N = {len(pl)}", len(pl), f"expC.fusion.{a}.N")', 1),
    ('ax.text(1.0, 1.0, "N = 6", transform=ax.transAxes,', 'ax.text(1.0, 1.0, f"N = {len(subs)}", transform=ax.transAxes,', 1),
    ('"(epochs retained under both rejections), N = 6 listeners with MEG and EEG sensor data; interval = mean +- "\n'
     '            "t(0.975, 5) SD / sqrt(6); open markers',
     'f"(epochs retained under both rejections), N = {len(subs)} listeners with MEG and EEG sensor data; interval = mean +- "\n'
     '            f"t(0.975, {len(subs) - 1}) SD / sqrt({len(subs)}); open markers', 1),
    ('N=6, listeners=subs,', 'N=len(subs), listeners=subs,', 1),
]
S["fig4.py"] = [
    ('len(subs) == gs["n_meg"] == 12', 'len(subs) == gs["n_meg"]', 1),
    ('assert A.shape == B.shape == (12, 31)', 'assert A.shape == B.shape == (len(subs), 31)', 1),
    ('"(2 x 12 x 31) and the H1-mean column")', 'f"(2 x {len(subs)} x 31) and the H1-mean column")', 1),
    ('F.key("b", "N = 12 (caption)", gs["n_meg"],', 'F.key("b", f"N = {gs[\'n_meg\']} (caption)", gs["n_meg"],', 1),
    ('"N = 12), HG and STG ROI source RDMs (MEG, N = 9).', 'f"N = {gs[\'n_meg\']}), HG and STG ROI source RDMs (MEG, N = 9).', 1),
    ('"overlap-corrected, in each of the 31 windows (columns, time = window centre); rows = the 12 listeners, "',
     'f"overlap-corrected, in each of the 31 windows (columns, time = window centre); rows = the {gs[\'n_meg\']} listeners, "', 1),
]
S["fig4.py"] += [  # m14: at N = 14 a negative cluster passes FWER p < 0.05 (gradiometers, A1, correlation distance);
    # the panel rule draws every two-sided cluster below alpha, so the positivity assertion is replaced by a record
    ('    assert signs_drawn == {"positive"}, signs_drawn\n',
     '    neg_drawn = [dict(trace=k, **{f: d[f] for f in ("start_ms", "end_ms", "p_fwer")}) for k, v in a_out.items()\n'
     '                 for d in v["clusters_drawn"] if d["sign"] == "negative"]  # m14: drawn by the same two-sided rule\n', 1),
    ('"two-sided sign-flip cluster-mass clusters with FWER p < 0.05 (all drawn clusters are positive).",',
     '"two-sided sign-flip cluster-mass clusters with FWER p < 0.05" + (" (all drawn clusters are positive)." if not neg_drawn\n'
     '            else "; negative clusters are drawn in the bar style of their method (listed in negative_clusters_drawn)."),', 1),
    ('cluster_alpha=alpha_cl, cluster_signs_drawn=sorted(signs_drawn), per_trace=a_out,',
     'cluster_alpha=alpha_cl, cluster_signs_drawn=sorted(signs_drawn), negative_clusters_drawn=neg_drawn, per_trace=a_out,', 1),
]
S["fig5.py"] = [
    ('assert g["n"] == gs["n_meg"] == 12 and', 'assert g["n"] == gs["n_meg"] and', 1),
    ('assert len(z) == 12\n', 'assert len(z) == gs["n_meg"]\n', 1),
    ('ntxt = F.key("a", "N = 12", gs["n_meg"],', 'ntxt = F.key("a", f"N = {gs[\'n_meg\']}", gs["n_meg"],', 1),
    ('"word-type relabelling null (same null for every method), gradiometers, N = 12; rows: cross-validated "',
     'f"word-type relabelling null (same null for every method), gradiometers, N = {gs[\'n_meg\']}; rows: cross-validated "', 1),
    ('"HuBERT-base hidden layer (rows 0-12) per 50-ms window, for gradiometers (N = 12) and the HG and STG ROI "',
     'f"HuBERT-base hidden layer (rows 0-12) per 50-ms window, for gradiometers (N = {gs[\'n_meg\']}) and the HG and STG ROI "', 1),
]
S["fig5.py"] += [  # m14: a new listener's z reaches past the fixed upper limit 23; the x range now follows the data
    # (upper limit = next multiple of 5 above the largest drawn z, plus the original 3-unit margin; never below 23)
    ('    ax.set_xlim(*LA["xlim"])\n',
     '    zmax_rows = max(max(g["z_per_participant"][r[0]]) for r in ROWS)  # m14: x range follows the data\n'
     '    LA["xlim"] = (LA["xlim"][0], max(LA["xlim"][1], float(5 * np.ceil(zmax_rows / 5) + 3.0)))\n'
     '    ax.set_xlim(*LA["xlim"])\n', 1),
    ('    ax.set_xticks([0, 5, 10, 15, 20])\n',
     '    ax.set_xticks(list(range(0, int(LA["xlim"][1]), 5 if LA["xlim"][1] <= 23.0 else 10)))  # m14\n', 1),
]
S["fig6.py"] = [
    ('C0 = FL.REAL / "C0_inventory.json"', 'C0 = FL.V / "real" / "results" / "C0_inventory.json"  # m14: C0 unchanged (frozen tree)', 1),
]
S["figS10.py"] = [
    ('def main():\n    F = FL.Fig4(STEM, __file__, {"S10": "M"})', 'def main():\n    global H\n    F = FL.Fig4(STEM, __file__, {"S10": "M"})', 1),
    ('assert rdms.shape == (12, 2016) and len(subs) == 12 == gs["n_meg"]',
     'assert rdms.shape == (len(subs), 2016) and len(subs) == gs["n_meg"]', 1),
    ('    show = sorted(subs, key=num_id)\n',
     '    show = sorted(subs, key=num_id)\n'
     '    # m14: two rows of as many columns as needed; the matrix size shrinks to fit the 180-mm width, vertical gaps\n'
     '    # and the colour-bar offset keep their v4 values (12 listeners: unchanged layout)\n'
     '    ncol = -(-len(show) // 2)\n'
     '    v_gap, cb_gap, bottom = L["top"][1] - L["top"][0] - L["size"], L["cb_y"] - L["top"][1] - L["size"], H - L["cb_y"]\n'
     '    size0 = L["size"]  # the v4 matrix size (6 columns), for the key offset below\n'
     '    L["size"] = min(L["size"], (W - L["left"] - (ncol - 1) * L["gap"] - 1.0) / ncol)  # lint: layout\n'
     '    L["top"] = [L["top"][0], L["top"][0] + L["size"] + v_gap]\n'
     '    L["cb_y"] = L["top"][1] + L["size"] + cb_gap\n'
     '    H = L["cb_y"] + bottom\n', 1),
    ('r, j = divmod(k, 6)', 'r, j = divmod(k, ncol)', 1),
    # m14: the colour bar is centred on the grid and the key follows it at the v4 offset (both equal the v4 positions
    # for 6 columns); with 7 narrower columns the v4 column-based positions put the key on the colour bar
    ('    cx = L["left"] + 2 * (L["size"] + L["gap"]) + (2 * L["size"] + L["gap"] - L["cb_w"]) / 2\n',
     '    cx = L["left"] + (ncol * L["size"] + (ncol - 1) * L["gap"] - L["cb_w"]) / 2  # m14: centred on the grid\n', 1),
    ('    kx = L["left"] + 4 * (L["size"] + L["gap"])\n',
     '    key_dx = 4 * (size0 + L["gap"]) - (2 * (size0 + L["gap"]) + (2 * size0 + L["gap"] - L["cb_w"]) / 2 + L["cb_w"])\n'
     '    kx = cx + L["cb_w"] + key_dx  # m14: after the colour bar, at the v4 offset\n', 1),
    ('F.key("S10", "N = 12 (caption)", gs["n_meg"],', 'F.key("S10", f"N = {gs[\'n_meg\']} (caption)", gs["n_meg"],', 1),
]
S["figS11.py"] = [
    ('assert len(t) == nw and e["n"] == gs["n_meg"] == 12, (key, e["n"])', 'assert len(t) == nw and e["n"] == gs["n_meg"], (key, e["n"])', 1),
    ('ntxt = F.key("S11", "N = 12", gs["n_meg"],', 'ntxt = F.key("S11", f"N = {gs[\'n_meg\']}", gs["n_meg"],', 1),
    ('plotted="Group t (N = 12, gradiometers, overlap-corrected) per 50-ms window for each "',
     'plotted=f"Group t (N = {gs[\'n_meg\']}, gradiometers, overlap-corrected) per 50-ms window for each "', 1),
]
S["figS12.py"] = [
    ('TITLE = {"v3_reference_M2": "M2 (v3 reference map)"}', 'TITLE = {"v3_reference_M2": "M2 (pre-specified map)"}', 1),
]


# ---- other copies: (source rel to V, destination rel to V, substitutions)
M4 = "figures/matlab_v4"
CK = "figures/chk_fig"
MC = [  # MATLAB clone code_m14: in-place edits of the cloned files (the clone is made by cp -c -R before this runs)
    ("mv4_paths.m", [("P.code  = fullfile(P.mv4, 'code');", "P.code  = fullfile(P.mv4, 'code_m14');", 1),
                     ("P.out   = fullfile(P.mv4, 'out');", "P.out   = fullfile(P.mv4, 'out_m14');", 1),
                     ("P.work  = fullfile(P.mv4, 'work');", "P.work  = fullfile(P.mv4, 'work_m14');", 1),
                     ("P.logs  = fullfile(P.mv4, 'logs');", "P.logs  = fullfile(P.mv4, 'logs_m14');", 1)]),
    ("v4_paths.m", [("P.maps = fullfile(P.F, 'maps');", "P.maps = fullfile(P.F, 'maps_m14');", 1)]),
    ("v4_fig1d.m", [
        ("r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);",
         "r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', r5k(key), 'values_file', values_file, 'field', field);", 1),
        ("'N_key', f.nkey,", "'N_key', r5k(f.nkey),", 1),
        ("f.nkey, 'real/results/group/group_sensor.json', ...", "f.nkey, 'real_meg14/results/group/group_sensor.json', ...", 1),
        ("'checkers_local/CHK-FIG/chk_fig1d.json'", "'figures/chk_fig/out_m14/chk_fig1d.json'", 2),
        ("V.N = struct('grad', ng, 'mag', nm, 'eeg', ne, 'keys', struct('grad', 'num:results_remote/real/group/group_sensor.json:n_meg', 'mag', 'num:results_remote/real/group/group_sensor.json:n_meg', 'eeg', 'num:results_remote/real/group/group_sensor.json:n_eeg'));",
         "V.N = struct('grad', ng, 'mag', nm, 'eeg', ne, 'keys', struct('grad', 'real.group_sensor.n_meg', 'mag', 'real.group_sensor.n_meg', 'eeg', 'real.group_sensor.n_eeg'));", 1),
        ("(`num:results_remote/real/group/group_sensor.json:n_meg`, `num:results_remote/real/group/group_sensor.json:n_meg`, `num:results_remote/real/group/group_sensor.json:n_eeg`)",
         "(`real.group_sensor.n_meg`, `real.group_sensor.n_meg`, `real.group_sensor.n_eeg`)", 1),
        ("'- **Data.** `real/results/group/sensor_searchlight_and_topo.npz` (8658a8b99a1f3eb5594d3a7b5b3ecd61) via `figures/matlab_v4/work/topo_inputs.mat`; run list `work/export_inputs.json`.', ...",
         "['- **Data.** `real_meg14/results/group/sensor_searchlight_and_topo.npz` (' mv4_md5(fullfile(P.V, 'real_meg14', 'results', 'group', 'sensor_searchlight_and_topo.npz')) ') via `figures/matlab_v4/work_m14/topo_inputs.mat`; run list `work_m14/export_inputs.json`.'], ...", 1)]),
    ("v4_fig4c.m", [
        ("r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);",
         "r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', r5k(key), 'values_file', values_file, 'field', field);", 1),
        ("srcj = 'real/results/group/group_sensor_sl.json';", "srcj = 'real_meg14/results/group/group_sensor_sl.json';", 1),
        ("'key', [GSL '/n'], 'also', 'num:results_remote/real/group/group_sensor.json:n_meg');",
         "'key', r5k([GSL '/n']), 'also', 'real.group_sensor.n_meg');", 1),
        ("'NEEDS_KEY', 'real/results/group/sensor_searchlight_and_topo.npz',", "'NEEDS_KEY', 'real_meg14/results/group/sensor_searchlight_and_topo.npz',", 1),
        ("sprintf('- **N.** %d listeners (`%s/n`).', double(T.ssl_n), GSL), ...", "sprintf('- **N.** %d listeners (`%s`).', double(T.ssl_n), r5k([GSL '/n'])), ...", 1),
        ("'- **Data.** `real/results/group/sensor_searchlight_and_topo.npz` (8658a8b99a1f3eb5594d3a7b5b3ecd61) and `group_sensor_sl.json` (58ae8a59627586eb55e3ade88da6cd36) via `figures/matlab_v4/work/topo_inputs.mat`.', ...",
         "['- **Data.** `real_meg14/results/group/sensor_searchlight_and_topo.npz` (' mv4_md5(fullfile(P.V, 'real_meg14', 'results', 'group', 'sensor_searchlight_and_topo.npz')) ') and `group_sensor_sl.json` (' mv4_md5(fullfile(P.V, 'real_meg14', 'results', 'group', 'group_sensor_sl.json')) ') via `figures/matlab_v4/work_m14/topo_inputs.mat`.'], ...", 1)]),
]
R5K_M = r"""function k = r5k(k)
% R5K  MATLAB mirror of r5map.py (EXEC-PIPE 2026-12-09, registry batch R5) for the keys written by v4_fig1d.m and
% v4_fig4c.m in figures/matlab_v4/code_m14: rerun group-file keys -> real.<stem>.<path with dots>; chk.fig.{fig1d,
% fig4c,maxwell}.* -> real.fig.*; NEEDS_KEY and empty keys unchanged; any other key is an error.
if isempty(k) || strcmp(k, 'NEEDS_KEY') || startsWith(k, 'real.'), return; end
tok = regexp(k, '^num:results_remote/real/group/(group_sensor|group_sensor_sl|group_fig3b|group_fusion|group_c4|group_source|group_srcregr|group_theory_models)\.json:(.+)$', 'tokens', 'once');
if ~isempty(tok)
    parts = regexprep(strsplit(tok{2}, '/'), '[^A-Za-z0-9_+~-]', '~');
    k = ['real.' tok{1} '.' strjoin(parts, '.')];
    return
end
pre = {'chk.fig.fig1d.', 'chk.fig.fig4c.', 'chk.fig.maxwell.'};
for i = 1:numel(pre)
    if startsWith(k, pre{i}), k = ['real.fig.' k(numel('chk.fig.') + 1:end)]; return; end
end
error('r5k: no R5 rule for key %s', k);
end
"""
PY = [  # (source, destination, substitutions)
    (f"{M4}/code/export_inputs.py", f"{C14}/export_inputs_m14.py", [
        ('WORK = MV4 / "work"', 'WORK = MV4 / "work_m14"', 1),
        ('GROUP = V / "real" / "results" / "group"', 'GROUP = V / "real_meg14" / "results" / "group"', 1),
        ('"times": V / "real" / "results" / "C2C6_example_E9.npz",', '"times": V / "real_meg14" / "results" / "C2C6_example_E9.npz",', 1),
        ('"cfg_real": V / "real" / "code" / "config_real.json",', '"cfg_real": V / "real_meg14" / "config_real_meg14.json",', 1)]),
    (f"{CK}/code/chk_fig1d.py", f"{CK}/code_m14/chk_fig1d_m14.py", [
        ('OUT = V / "figures" / "chk_fig" / "out"', 'OUT = V / "figures" / "chk_fig" / "out_m14"', 1),
        ('(V / "real/code/config_real.json")', '(V / "real_meg14/config_real_meg14.json")', 1),
        ('V / "real/cache" / f"{s}_epochs.npz"', 'V / "real_meg14/cache" / f"{s}_epochs.npz"', 1),
        ('V / "real/results/subjects" / f"{s}_sensorextras.npz"', 'V / "real_meg14/results/subjects" / f"{s}_sensorextras.npz"', 1),
        ('M / "work/fig1d_values.mat"', 'M / "work_m14/fig1d_values.mat"', 1),
        # the MATLAB comparison follows the current fig1d_proto.m field names (lead decision MINOR-1 made the mean of
        # the per-listener pair RMS the primary 'grad' map and the grand-average pair RMS the variant)
        ('for key, mine, mine_ch in (("grad", rms_of_ga, stems), ("mag", mag, per["mag"]["ch"]), ("eeg", eeg, per["eeg"]["ch"]),\n'
         '                               ("grad_variant_mean_of_listener_rms", mean_of_rms, stems)):',
         'for key, mine, mine_ch in (("grad", mean_of_rms, stems), ("mag", mag, per["mag"]["ch"]), ("eeg", eeg, per["eeg"]["ch"]),\n'
         '                               ("grad_variant_rms_of_grand_average", rms_of_ga, stems)):', 1),
        ('M / "out/fig1d_proto.json"', 'M / "out_m14/fig1d_proto.json"', 1)]),
    (f"{CK}/code/chk_fig4c.py", f"{CK}/code_m14/chk_fig4c_m14.py", [
        ('OUT = V / "figures" / "chk_fig" / "out"', 'OUT = V / "figures" / "chk_fig" / "out_m14"', 1),
        ('(V / "real/code/config_real.json")', '(V / "real_meg14/config_real_meg14.json")', 1),
        ('V / "real/results/group/group_sensor_sl.json"', 'V / "real_meg14/results/group/group_sensor_sl.json"', 1),
        ('V / "real/results/subjects" / f"{s}_sensorextras.npz"', 'V / "real_meg14/results/subjects" / f"{s}_sensorextras.npz"', 1),
        ('V / "real/results/group/sensor_searchlight_and_topo.npz"', 'V / "real_meg14/results/group/sensor_searchlight_and_topo.npz"', 2),
        ('M / "work/fig4c_values.mat"', 'M / "work_m14/fig4c_values.mat"', 1),
        ('M / "out/fig4c_proto.json"', 'M / "out_m14/fig4c_proto.json"', 1)]),
    (f"{CK}/code/chk_maxwell.py", f"{CK}/code_m14/chk_maxwell_m14.py", [
        ('OUT = V / "figures/chk_fig/out"', 'OUT = V / "figures/chk_fig/out_m14"', 1),
        ('(V / "real/code/config_real.json")', '(V / "real_meg14/config_real_meg14.json")', 1),
        ('V / "real/cache" / f"{s}_epochs.npz"', 'V / "real_meg14/cache" / f"{s}_epochs.npz"', 1)]),
    ("figures/code/figS1.py", f"{C14}/figS1_m14.py", [
        ('return f"v2 model {k[len(\'V2_M\'):]}"', 'return {"1": "loudness model", "2": "centroid model", "3": "manner-prototype model"}[k[len(\'V2_M\'):]]', 1),
        ('return "v2 legacy model"', 'return "legacy model"', 1),
        ("\"(supplementary only)' in the v3 freeze), each shown as the rank of each word pair's \"",
         "\"(supplementary only)' in the frozen model plan), each shown as the rank of each word pair's \"", 1),
        ('note="W-A\'s earlier S1 also showed a sibilant-onset RDM; in the v3 freeze that RDM (COV_sibilant) is a "\n'
         '                 "covariate, not an exploratory model, so it is not drawn. Place and voicing are the v3 exploratory "\n'
         '                 "models added to the four v2 models.")',
         'note="The sibilant-onset RDM (COV_sibilant) is a covariate in the frozen model plan, not an exploratory "\n'
         '                 "model, so it is not drawn. Place and voicing are exploratory models added to the four earlier "\n'
         '                 "models.")', 1)]),
]


def md5(b):
    return hashlib.md5(b).hexdigest()


def apply(txt, subs, name):
    done = []
    for a, b, n in subs:
        c = txt.count(a)
        if c != n:
            raise SystemExit(f"{name}: expected {n} occurrence(s), found {c}: {a[:90]!r}")
        txt = txt.replace(a, b)
        done.append({"old": a, "new": b, "count": n})
    return txt, done


def header(txt, line):
    if txt.startswith("#!"):
        first, rest = txt.split("\n", 1)
        return first + "\n" + line + rest
    return line + txt


def main():
    out = V / C14
    out.mkdir(parents=True, exist_ok=True)
    (V / CK / "code_m14").mkdir(parents=True, exist_ok=True)
    rec = {"what": "N = 14 copies of the figure, checker and MATLAB scripts (E6/E7 MEG extension, EXEC-PIPE "
                   "2026-12-09); originals unchanged; every substitution asserted to occur the stated number of times",
           "copies": {}}
    jobs = [(f"{V4C}/{n}", f"{C14}/{n.replace('.py', '_m14.py')}", s) for n, s in S.items()] + PY
    for src_rel, dst_rel, subs in jobs:
        src, dst = V / src_rel, V / dst_rel
        assert not dst.exists() or dst.read_text().startswith(("#", '"""')), dst
        txt, done = apply(src.read_text(), subs, src_rel)
        txt = header(txt, f"# {dst.name} -- EXEC-PIPE 2026-12-09: N = 14 copy of {src_rel} (md5 {md5(src.read_bytes())}); "
                          f"substitutions in {C14}/COPIES.json.\n")
        if not dst.exists() or dst.read_text() != txt:
            dst.write_text(txt)
        compile(txt, str(dst), "exec")
        rec["copies"][dst_rel] = {"source": src_rel, "source_md5": md5(src.read_bytes()), "copy_md5": md5(dst.read_bytes()),
                                  "substitutions": done}
    mc = V / M4 / "code_m14"
    assert mc.is_dir(), "clone figures/matlab_v4/code_m14 first (cp -c -R)"
    for name, subs in MC:
        src, dst = V / M4 / "code" / name, mc / name
        txt, done = apply(src.read_text(), subs, name)
        if dst.read_text() != txt:   # an unedited clone gets the edits; an already edited copy must equal them
            assert md5(dst.read_bytes()) == md5(src.read_bytes()), f"{dst} is neither an unedited clone nor the edit"
            dst.write_text(txt)
        rec["copies"][f"{M4}/code_m14/{name}"] = {"source": f"{M4}/code/{name}", "source_md5": md5(src.read_bytes()),
                                                  "copy_md5": md5(dst.read_bytes()), "substitutions": done}
    (mc / "r5k.m").write_text(R5K_M)
    rec["copies"][f"{M4}/code_m14/r5k.m"] = {"source": None, "new_file": True, "copy_md5": md5((mc / "r5k.m").read_bytes())}
    (out / "COPIES.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v["copy_md5"] for k, v in rec["copies"].items()}, indent=1))


if __name__ == "__main__":
    main()
