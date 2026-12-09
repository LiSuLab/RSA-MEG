function v4_figS9()
% V4_FIGS9  Package $F/maps/FigS9 (MAP_SPEC_V4 r4 section 2.8 with S1-A1): whole-cortex maps, lh / rh lateral pairs,
% four per row. Rows 1-3: C4 window maps (mean partial rho over the windows inside 50-250 ms, N = 9) of items A1, B1,
% A1-B1 for M1, M2d, M2e (Exp E) and M2 (v3 C4 crossnobis); grey where |t| < the cluster-forming t; cluster outlines
% (v3 rule; Exp E clusters re-identified from the stored t maps) and the v3 annotation. Row 4: encoding model A1 and
% B1 (group mean of cross-validated r minus its null mean; grey where |t| < threshold or without data) and ROI
% cross-talk HG and STG (vertex-mean CTF energy share, per mille, no threshold). Three scales (RSA, encoding,
% cross-talk), each shared within its block. Cross-talk tiles carry a 0.5 pt #666666 outline of the cortex (CHK-FIG
% stage 1A F2; SEQ_BLUE starts at white and these tiles have no grey underlay). Input: work/v4/figS9_inputs.mat and
% export_inputs_v4.json.
t0 = mv4_utc();
P = mv4_setup();
P4 = v4_paths();
S = mv4_style();
C = v4_cfg();
SIL = struct('col', S.ink2, 'lw', 0.5, 'thr255', 250);   % cross-talk tile outline (F2; 0.5 pt = paper minimum line weight, lead 2026-12-09); thr255 = acceptance rule
inp = fullfile(P4.w4, 'figS9_inputs.mat');
D = load(inp);
ejf = fullfile(P4.w4, 'export_inputs_v4.json');
E = jsondecode(fileread(ejf));
maps = E.checks.FigS9.maps; if isstruct(maps), maps = num2cell(maps); end
G = mv4_fsavg();
rows = reshape(cellstr(D.rows), 1, []);
items = reshape(cellstr(D.items), 1, []); meths = reshape(cellstr(D.methods), 1, []); rois = reshape(cellstr(D.rois), 1, []);
assert(isequal(meths, {'M1', 'M2d', 'M2e', 'M2'}) && isequal(items, {'A1', 'B1', 'A1_minus_B1'}) && isequal(rois, {'HG', 'STG'}));
assert(numel(rows) == 14 && numel(maps) == 14);
alpha = maps{1}.alpha;
assert(all(cellfun(@(m) m.alpha == alpha && m.n == maps{1}.n, maps)), 'alpha or N differs between maps');
vr = double(D.vmax_rsa); ve = double(D.vmax_enc); vc = double(D.ctf_max);
RM = double(D.rsa_mean); RS = logical(D.rsa_shown);
EM = double(D.enc_mean); ES = logical(D.enc_shown); valid = logical(D.enc_valid(:));
CT = double(D.ctf_pm);
% block maxima recomputed (v3 fig6.py rule)
assert(abs(vr - max(arrayfun(@(k) max([0; abs(RM(k, RS(k, :)))']), 1:12))) < 1e-12);
assert(abs(ve - max(arrayfun(@(k) max([0; abs(EM(k, ES(k, :)))']), 1:2))) < 1e-12);
assert(abs(vc - max(CT(:))) < 1e-12);
L = struct('W', 180, 'H', 150, 'left', 13.0, 'top', 12.0, 'bw', 19.6, 'bh', 13.2, 'b_gap_h', 0.3, 'col_gap', 2.5, ...
    'row_pitch', 24.0, 'txt_dy', 0.1, 'hdr_up', 4.2, 'view_up', 0.4, 'lab_dx', 1.0, 'cb_h', 1.4, ...
    'cb1_y', 79.5, 'key_y', 78.0, 'r4_y', 98.5, 'r4_hdr_up', 1.5, 'cb2_y', 118.0);
spec = v4_pkg_new('FigS9', L.W, L.H);
late = {};
pair_w = 2 * L.bw + L.b_gap_h;
xcol = @(c) L.left + (c - 1) * (pair_w + L.col_gap);
labs = {'left', 'right'};
for c = 1:4
    spec = mv4_spec_text(spec, xcol(c) + pair_w / 2, L.top - L.hdr_up, meths{c}, 'size', S.fs_label, 'weight', 'bold', 'va', 'bottom');
    for k = 1:2
        spec = mv4_spec_text(spec, xcol(c) + (k - 1) * (L.bw + L.b_gap_h) + L.bw / 2, L.top - L.view_up, labs{k}, ...
            'size', S.fs_tick, 'va', 'bottom', 'color', S.ink2);
    end
end
tiles = {}; ann = {}; nums = {};
rowlab = strrep(items, '_minus_', char(8722));
for r = 1:3
    y = L.top + (r - 1) * L.row_pitch;
    spec = mv4_spec_text(spec, L.left - L.lab_dx, y + L.bh / 2, rowlab{r}, 'size', S.fs_label, 'weight', 'bold', ...
        'ha', 'right', 'va', 'center');
    for c = 1:4
        k = (r - 1) * 4 + c;
        assert(strcmp(rows{k}, [items{r} '|' meths{c}]), 'row order');
        mi = maps{k};
        outl = v4_cluster_outl(reshape(logical(D.sets{k}), [], 5124), D.styles{k});
        o = struct('cmap', S.cmap_div, 'clim', [-vr vr], 'show_rule', @(x) isfinite(x), 'mask', RS(k, :)');
        [spec, late, trs] = v4_pair(spec, late, G, RM(k, :)', o, xcol(c), y, L.bw, L.bh, L.b_gap_h, ...
            sprintf('%s_%s', meths{c}, items{r}), outl);
        for q = 1:2, trs{q}.map_key = mi.map_key; trs{q}.json_key = mi.json_key; trs{q}.n_mask_ico4 = sum(RS(k, :)); end
        tiles = [tiles trs]; %#ok<AGROW>
        [spec, ann, nums] = annotate(spec, ann, nums, mi, D.annotation{k}, xcol(c) + pair_w / 2, y + L.bh + L.txt_dy, ...
            sprintf('%s %s', meths{c}, rowlab{r}));
    end
end
% row 4: encoding model A1, B1; ROI cross-talk HG, STG
y4 = L.r4_y;
hdr4 = {'encoding model A1', 'encoding model B1', 'ROI cross-talk HG', 'ROI cross-talk STG'};
for c = 1:4
    spec = mv4_spec_text(spec, xcol(c) + pair_w / 2, y4 - L.r4_hdr_up, hdr4{c}, 'size', S.fs_label, 'weight', 'bold', 'va', 'bottom');
end
for e = 1:2
    k = 12 + e;
    assert(strcmp(rows{k}, [items{e} '|encoding']), 'encoding row order');
    mi = maps{k};
    assert(mi.n_without_data == sum(~valid));
    outl = v4_cluster_outl(reshape(logical(D.sets{k}), [], 5124), D.styles{k});
    o = struct('cmap', S.cmap_div, 'clim', [-ve ve], 'show_rule', @(x) isfinite(x), 'mask', ES(e, :)');
    [spec, late, trs] = v4_pair(spec, late, G, EM(e, :)', o, xcol(e), y4, L.bw, L.bh, L.b_gap_h, ['encoding_' items{e}], outl);
    for q = 1:2, trs{q}.map_key = mi.map_key; trs{q}.json_key = mi.json_key; trs{q}.n_mask_ico4 = sum(ES(e, :)); end
    tiles = [tiles trs]; %#ok<AGROW>
    [spec, ann, nums] = annotate(spec, ann, nums, mi, D.annotation{k}, xcol(e) + pair_w / 2, y4 + L.bh + L.txt_dy, ...
        sprintf('encoding model %s', items{e}));
end
for q = 1:2
    o = struct('cmap', S.cmap_seq, 'clim', [0 vc], 'show_rule', @(x) isfinite(x));
    [spec, late, trs] = v4_pair(spec, late, G, CT(q, :)', o, xcol(2 + q), y4, L.bw, L.bh, L.b_gap_h, ['ctf_' rois{q}]);
    for z = 1:2
        trs{z}.map_key = sprintf('group_ctf_maps.npz:%s__vertexmean_energy__mean x 1e3', rois{q});
        [late, trs{z}.silhouette] = silhouette(late, G, trs{z}, SIL);
    end
    tiles = [tiles trs]; %#ok<AGROW>
end
spec.items = [spec.items late];
% colour bars and outline key
tr_ = mv4_floor_sig(vr, 2); tk1 = [-tr_ 0 tr_];
spec = v4_spec_colorbar(spec, [L.left + 6, L.cb1_y, 60, L.cb_h], S.cmap_div, [-vr vr], tk1, v4_fmt_ticks(tk1), ...
    ['partial ' char(961)], 'h', 'none', [], 'rsa');
spec.items{end}.label_side = 'right';
[spec, keylab] = v4_cluster_key(spec, xcol(3), L.key_y, alpha);
te = mv4_floor_sig(ve, 2); tk2 = [-te 0 te];
spec = v4_spec_colorbar(spec, [L.left + 6, L.cb2_y, 55, L.cb_h], S.cmap_div, [-ve ve], tk2, v4_fmt_ticks(tk2), ...
    ['r ' char(8722) ' null mean'], 'h', 'none', [], 'encoding');
spec.items{end}.label_side = 'right';
tc = mv4_floor_sig(vc, 2); tk3 = [0 tc];
spec = v4_spec_colorbar(spec, [xcol(3) + 6, L.cb2_y, 45, L.cb_h], S.cmap_seq, [0 vc], tk3, v4_fmt_ticks(tk3), ...
    ['cross-talk share (' char(8240) ')'], 'h', 'none', [], 'ctf');
spec.items{end}.label_side = 'right';
% ---------------- values.json
V = struct();
V.panel_id = 'FigS9'; V.family = 'A';
V.quantity = ['Rows 1-3: C4 window maps of items A1, B1, A1-B1 for M1, M2d, M2e and M2 (mean partial rho); row 4: ' ...
    'encoding model A1 and B1 (cross-validated r minus its null mean) and ROI cross-talk HG and STG (per mille)'];
V.definition = ['C4 window map = partial Spearman rho averaged over the analysis windows inside 50-250 ms, group mean ' ...
    'over listeners. M1 correlation RSA, M2d crossnobis with diagonal normalisation, M2e crossnobis without ' ...
    'normalisation (Exp E, e17_maps.npz), M2 crossnobis with full normalisation (v3 C4_maps.npz). Encoding model = ' ...
    'group mean of the cross-validated r minus its null mean (srcregr_maps.npz). ROI cross-talk = vertex-mean CTF ' ...
    'energy share of the ROI (group_ctf_maps.npz), per mille, no threshold.'];
V.N = struct('value', maps{1}.n, 'key_expE', 'expE.N', 'key_v3', 'num:results_remote/real/group/group_c4.json:crossnobis/A1/window_[50, 250]/n');
V.scales = struct( ...
    'rsa', struct('lut', 'DIV', 'clim', [-vr vr], 'ticks', tk1, 'rule', 'max |mean| over the shown vertices of the 12 RSA maps', 'key', 'NEEDS_KEY'), ...
    'encoding', struct('lut', 'DIV', 'clim', [-ve ve], 'ticks', tk2, 'rule', 'max |mean| over the shown vertices of the 2 encoding maps', 'key', 'NEEDS_KEY'), ...
    'cross_talk', struct('lut', 'SEQ_BLUE', 'clim', [0 vc], 'ticks', tk3, 'rule', 'max over HG and STG of the per-mille map', 'key', 'NEEDS_KEY'), ...
    'tick_rule', 'end ticks = limit truncated to 2 significant digits');
V.cross_talk_outline = struct('color', '#666666', 'lw_pt', SIL.lw, 'rule', ['outer boundary of the projected ' ...
    'inflated surface: the tile window rendered once more with every vertex grey, its pixels with any channel < 250 ' ...
    'contoured at 0.5 (contourc), the longest closed contour'], 'tiles', 'ctf_HG_lh/rh, ctf_STG_lh/rh');
V.mask = 'RSA and encoding: colour where |t| >= the cluster-forming t (and data in every listener for encoding), drawn at the 0.5 iso-line of the interpolated indicator; cross-talk: every vertex';
V.vertices_without_data = struct('n', sum(~valid), 'key', 'NEEDS_KEY', 'source', 'srcregr_maps.npz valid_all', 'drawn', 'grey');
V.cluster_rule = sprintf('solid ink 0.6 pt = FWER p < %g (all such clusters); dashed = the largest cluster where all p >= %g; Exp E clusters re-identified from the stored t maps (export_inputs_v4.json)', alpha, alpha);
V.alpha = struct('value', alpha, 'key', 'cfg:stats/alpha/value', 'shown_as', mv4_fmt(alpha));
V.view = 'lh and rh lateral, fsaverage inflated surface (163,842 vertices), orthographic';
V.size_mm = [L.W L.H];
V.annotations = ann;
nums{end + 1} = numrec('alpha', alpha, strjoin(keylab, '; '), 'cfg:stats/alpha/value', 'config_A.json', 'stats/alpha/value');
nums{end + 1} = numrec('RSA colour limit', vr, 'colour-bar ends', 'NEEDS_KEY', 'figS9_inputs.mat', 'vmax_rsa');
nums{end + 1} = numrec('RSA end tick', tr_, mv4_fmt(tr_), 'NEEDS_KEY', 'figS9_inputs.mat', 'vmax_rsa truncated to 2 s.f.');
nums{end + 1} = numrec('encoding colour limit', ve, 'colour-bar ends', 'NEEDS_KEY', 'figS9_inputs.mat', 'vmax_enc');
nums{end + 1} = numrec('encoding end tick', te, mv4_fmt(te), 'NEEDS_KEY', 'figS9_inputs.mat', 'vmax_enc truncated to 2 s.f.');
nums{end + 1} = numrec('cross-talk maximum (per mille)', vc, 'colour-bar end', 'NEEDS_KEY', 'figS9_inputs.mat', 'ctf_max');
nums{end + 1} = numrec('cross-talk end tick', tc, mv4_fmt(tc), 'NEEDS_KEY', 'figS9_inputs.mat', 'ctf_max truncated to 2 s.f.');
nums{end + 1} = numrec('vertices without encoding data', sum(~valid), 'values.json', 'NEEDS_KEY', 'srcregr_maps.npz', 'valid_all');
nums{end + 1} = numrec('listeners', maps{1}.n, 'legend', 'expE.N', 'group_e17.json', 'n');
V.numbers = nums;
V.layout = struct('content_bottom_mm', L.cb2_y + L.cb_h + 4.0, 'box_mm', [L.W L.H], ...
    'note', 'four pairs per row at the FigS7 tile size; rows spread over the D8 box');
V.text_on_panel = [meths, {'left', 'right'}, rowlab, hdr4, cellfun(@(a) a.text, ann, 'UniformOutput', false), ...
    v4_fmt_ticks(tk1), v4_fmt_ticks(tk2), v4_fmt_ticks(tk3), {['partial ' char(961)], ['r ' char(8722) ' null mean'], ...
    ['cross-talk share (' char(8240) ')']}];
V.tiles = tiles;
readme = {'# FigS9: whole-cortex maps per method (map package, EXEC-FIG)', '', ['- **Quantity.** ' V.quantity '.'], ...
    ['- **Definition.** ' V.definition], ...
    sprintf('- **Scales.** RSA DIV +-%.5f, encoding DIV +-%.4f, cross-talk SEQ 0-%.3f per mille (all NEEDS_KEY).', vr, ve, vc), ...
    ['- **Outlines.** ' V.cluster_rule '.'], ...
    [sprintf('- **Cross-talk tiles.** %g pt #666666 outline of the cortex (', SIL.lw) V.cross_talk_outline.rule ').'], ...
    sprintf('- **Encoding model.** %d vertices without data in every listener are grey (NEEDS_KEY).', sum(~valid)), ...
    '- **Keys.** Exp E `expE.grp.<M>~<item>~window_~50~~250~.clusters.<i>.{n_nodes,p_fwer}`; M2 `num:...group_c4.json:crossnobis/<item>/window_[50, 250]/clusters/<i>/...`; encoding `num:...group_srcregr.json:<item>/window_[50, 250]/clusters/<i>/...`.', ...
    '- **Data.** `real/q2mod/results/e17/e17_maps.npz`, `group_e17.json`, `real/results/group/{C4_maps.npz, group_c4.json, srcregr_maps.npz, group_srcregr.json, group_ctf_maps.npz}` via `figures/matlab_v4/work/v4/figS9_inputs.mat`.'};
prov = mv4_prov(fullfile(P.code, 'v4_figS9.m'), [{inp, ejf}, G.files], t0);
out = v4_pkg_write(spec, V, readme, prov);
disp(out);
end

function [late, rec] = silhouette(late, G, tr, SIL)
% SILHOUETTE  Outline of the cortex for a tile without a grey underlay (CHK-FIG stage 1A F2): the tile's window rendered
% once more with no data colour (MV4_CORTEX_TILE, every vertex grey), pixels with any channel < SIL.thr255 = cortex,
% contourc at 0.5 on the zero-padded mask, the longest closed contour kept and appended to late as one line item
% (tile mm from the top-left; pixel centre (c, r) = ((c - 0.5) / Wp, (r - 0.5) / Hp) of the tile).
rect = tr.rect_mm;
oo = struct('surf', 'inflated', 'cmap', [1 1 1; 1 1 1], 'clim', [0 1], 'show_rule', @(x) false(size(x)), 'size_mm', rect(3:4));
[rgb, info] = mv4_cortex_tile(G, tr.hemi, 'lateral', zeros(2562, 1), oo);
assert(isequal(info.xlim, tr.xlim) && isequal(info.ylim, tr.ylim) && isequal(info.px, tr.px), 'window differs from the data tile');
m = double(any(rgb < SIL.thr255, 3));
assert(~any(m([1 end], :), 'all') && ~any(m(:, [1 end]), 'all'), 'cortex touches the tile edge');
Cc = contourc(m, [0.5 0.5]);
segs = {};
j = 1;
while j < size(Cc, 2)
    n = Cc(2, j);
    segs{end + 1} = Cc(:, j + 1:j + n)'; %#ok<AGROW>
    j = j + n + 1;
end
Wp = info.px(1); Hp = info.px(2);
tomm = @(p) [rect(1) + (p(:, 1) - 0.5) / Wp * rect(3), rect(2) + (p(:, 2) - 0.5) / Hp * rect(4)];
len = cellfun(@(p) sum(hypot(diff(p(:, 1)), diff(p(:, 2)))), cellfun(tomm, segs, 'UniformOutput', false));
[~, ord] = sort(len, 'descend');
xy = tomm(segs{ord(1)});
assert(norm(xy(1, :) - xy(end, :)) < 1e-9, 'outline not closed');
tmp = mv4_spec_lines(struct('items', {{}}), {xy}, SIL.col, SIL.lw, []);
late = [late tmp.items];
rec = struct('color', '#666666', 'lw', SIL.lw, 'n_items', 1, 'n_points', size(xy, 1), 'perimeter_mm', len(ord(1)), ...
    'n_contours', numel(segs), 'longest_other_mm', max([0, len(ord(2:end))]), 'mask_px', sum(m(:)), ...
    'rule', 'grey-only render of the same window, any channel < 250, contourc 0.5, longest closed contour');
end

function [spec, ann, nums] = annotate(spec, ann, nums, mi, atxt, x, y, label)
S = mv4_style();
txt = mi.annotation;
assert(strcmp(txt, strtrim(atxt)), 'annotation differs between the json and the mat file');
assert(~isempty(txt), 'a map without clusters');
spec = mv4_spec_text(spec, x, y, txt, 'size', S.fs_tick, 'va', 'top');
ann{end + 1} = struct('map', label, 'json_key', mi.json_key, 'source', mi.source, 'text', txt, 'n_significant', mi.n_significant, ...
    'drawn', mi.drawn);
nums{end + 1} = numrec(sprintf('%s annotated cluster size', label), mi.annotated_n_nodes, txt, mi.keys.n_nodes, mi.source, ...
    sprintf('%s/clusters/%d/n_nodes', mi.json_key, mi.annotated_index));
nums{end + 1} = numrec(sprintf('%s annotated cluster p (FWER)', label), mi.annotated_p_fwer, txt, mi.keys.p_fwer, mi.source, ...
    sprintf('%s/clusters/%d/p_fwer', mi.json_key, mi.annotated_index));
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);
end
