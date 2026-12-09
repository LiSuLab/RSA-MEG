function v4_figS7()
% V4_FIGS7  Package $F/maps/FigS7 (MAP_SPEC_V4 r4 section 2.7 with S0 D5 and S1-A1 codes; re-render of v3 FigS7):
% group t (N = 9) of the C4 RSA searchlight for the 13 HuBERT layer models, M2 (v3 "crossnobis") and M1 (v3
% "correlation"), lh / rh lateral; grey where |t| < the cluster-forming t; cluster outlines (v3 rule) and the v3
% annotation under each pair; DIV +-6 (display constant) with extend triangles. v3 layout constants (figS7.py LAYOUT).
% Input: work/v4/figS7_inputs.mat and export_inputs_v4.json (export_inputs_v4.py).
t0 = mv4_utc();
P = mv4_setup();
P4 = v4_paths();
S = mv4_style();
C = v4_cfg();
inp = fullfile(P4.w4, 'figS7_inputs.mat');
D = load(inp);
ejf = fullfile(P4.w4, 'export_inputs_v4.json');
E = jsondecode(fileread(ejf));
maps = E.checks.FigS7.maps; if isstruct(maps), maps = num2cell(maps); end
G = mv4_fsavg();
T = double(D.t); thr = double(D.thr(:)); shown = logical(D.shown);
dists = reshape(cellstr(D.dists), 1, []); layers = reshape(cellstr(D.layers), 1, []);
assert(isequal(dists, {'crossnobis', 'correlation'}));
code = containers.Map({'crossnobis', 'correlation'}, {'M2', 'M1'});
nl = numel(layers);
assert(size(T, 1) == 2 * nl && numel(maps) == 2 * nl);
alpha = maps{1}.alpha;
assert(all(cellfun(@(m) m.alpha == alpha && m.n == maps{1}.n, maps)), 'alpha or N differs between maps');
lim = C.figS7_clim_t;
L = struct('W', 180, 'H', 130, 'left', 9.0, 'top', 13.0, 'bw', 19.6, 'bh', 13.2, 'b_gap_h', 0.3, 'dist_gap', 1.6, ...
    'half_gap', 6.5, 'row_pitch', 16.6, 'txt_dy', 0.1, 'hdr_up', 6.2, 'view_up', 0.4, 'lab_dx', 0.8, ...
    'cb_h', 1.6, 'cb_dy', 2.0, 'cb_dy2', 3.0, 'cb_inset', 3.0, 'key_h', 8.0);
spec = v4_pkg_new('FigS7', L.W, L.H);
late = {};
n_half = ceil(nl / 2);
pair_w = 2 * L.bw + L.b_gap_h;
half_w = 2 * pair_w + L.dist_gap;
for hi = 0:1
    x0 = L.left + hi * (half_w + L.half_gap);
    for di = 1:2
        xp = x0 + (di - 1) * (pair_w + L.dist_gap);
        spec = mv4_spec_text(spec, xp + pair_w / 2, L.top - L.hdr_up, code(dists{di}), 'size', S.fs_label, 'weight', 'bold', 'va', 'bottom');
        labs = {'left', 'right'};
        for k = 1:2
            spec = mv4_spec_text(spec, xp + (k - 1) * (L.bw + L.b_gap_h) + L.bw / 2, L.top - L.view_up, labs{k}, ...
                'size', S.fs_tick, 'va', 'bottom', 'color', S.ink2);
        end
    end
end
spec = mv4_spec_text(spec, (L.left - L.lab_dx) / 2 + 0.2, L.top - L.view_up, sprintf('HuBERT\nlayer'), 'size', S.fs_tick, ...
    'ha', 'center', 'va', 'bottom', 'color', S.ink2);     % v3 had ha right at 8.2 mm; centred so the text stays inside the panel
tiles = {}; ann = {}; nums = {}; n_frac = 0;
for li = 1:nl
    hi = floor((li - 1) / n_half); ri = mod(li - 1, n_half);
    x0 = L.left + hi * (half_w + L.half_gap);
    y = L.top + ri * L.row_pitch;
    spec = mv4_spec_text(spec, x0 - L.lab_dx, y + L.bh / 2, strrep(layers{li}, 'C_L', 'L'), 'size', S.fs_label, ...
        'weight', 'bold', 'ha', 'right', 'va', 'center');
    for di = 1:2
        k = (di - 1) * nl + li;                          % export order: dists outer, layers inner
        mi = maps{k};
        assert(strcmp(mi.json_key, sprintf('%s/%s/window_[50, 250]', dists{di}, layers{li})), 'map order');
        sty = D.styles{k}; sets = logical(D.sets{k});
        if isempty(sets), sets = false(0, 5124); end
        outl = v4_cluster_outl(reshape(sets, [], 5124), sty);
        o = struct('cmap', S.cmap_div, 'clim', [-lim lim], 'show_rule', @(x) isfinite(x), 'mask', shown(k, :)');
        xp = x0 + (di - 1) * (pair_w + L.dist_gap);
        [spec, late, trs] = v4_pair(spec, late, G, T(k, :)', o, xp, y, L.bw, L.bh, L.b_gap_h, ...
            sprintf('%s_%s', code(dists{di}), layers{li}), outl);
        for q = 1:2, trs{q}.map_key = mi.map_key; trs{q}.json_key = mi.json_key; trs{q}.n_mask_ico4 = sum(shown(k, :)); end
        tiles = [tiles trs]; %#ok<AGROW>
        txt = mi.annotation;
        assert(strcmp(txt, strtrim(D.annotation{k})), 'annotation differs between the json and the mat file');
        assert(~isempty(txt), 'a map without clusters');
        tok = regexp(txt, 'p = (\d+)/([\d,]+)', 'tokens', 'once');
        if ~isempty(tok)   % CHK-FIG stage 1A F3: decimal p, 2 significant digits of the keyed value
            pk = mi.annotated_p_fwer;
            assert(abs(str2double(tok{1}) / str2double(strrep(tok{2}, ',', '')) - pk) < 1e-12, 'fraction differs from the keyed p');
            assert(pk >= 1e-4 && pk < 0.1, 'p outside the 2 s.f. display range');
            txt = regexprep(txt, 'p = \d+/[\d,]+', ['p = ' sprintf('%.2g', pk)]);
            n_frac = n_frac + 1;
        end
        spec = mv4_spec_text(spec, xp + pair_w / 2, y + L.bh + L.txt_dy, txt, 'size', S.fs_tick, 'va', 'top');
        ann{end + 1} = struct('map', mi.json_key, 'code', code(dists{di}), 'text', txt, 'n_significant', mi.n_significant, ...
            'drawn', mi.drawn); %#ok<AGROW>
        nums{end + 1} = numrec(sprintf('%s %s annotated cluster size', code(dists{di}), layers{li}), mi.annotated_n_nodes, txt, ...
            mi.keys.n_nodes, 'group_theory_c4.json', sprintf('%s/clusters/%d/n_nodes', mi.json_key, mi.annotated_index)); %#ok<AGROW>
        nums{end + 1} = numrec(sprintf('%s %s annotated cluster p (FWER)', code(dists{di}), layers{li}), mi.annotated_p_fwer, txt, ...
            mi.keys.p_fwer, 'group_theory_c4.json', sprintf('%s/clusters/%d/p_fwer', mi.json_key, mi.annotated_index)); %#ok<AGROW>
    end
end
spec.items = [spec.items late];
x2 = L.left + half_w + L.half_gap;
yb = L.top + (n_half - 1) * L.row_pitch + L.cb_dy;
[spec, keylab] = v4_cluster_key(spec, x2, yb, alpha);
tk = [-lim 0 lim];
spec = v4_spec_colorbar(spec, [x2 + pair_w + L.dist_gap + L.cb_inset, yb + L.cb_dy2, pair_w - 2 * L.cb_inset, L.cb_h], ...
    S.cmap_div, [-lim lim], tk, v4_fmt_ticks(tk), 't', 'h', 'both', [], 't');
% ---------------- values.json
supra = abs(T(shown));
n_beyond = sum(supra > lim);
V = struct();
V.panel_id = 'FigS7'; V.family = 'A';
V.quantity = 'Group t (N = 9) of the C4 RSA searchlight for each HuBERT layer model, M2 and M1';
V.definition = ['C4 map = partial Spearman rho over the analysis windows inside 50-250 ms; group t over listeners; ' ...
    'M2 = v3 "crossnobis" (crossnobis with full normalisation), M1 = v3 "correlation" (correlation RSA). Grey where ' ...
    '|t| < the cluster-forming t of the map.'];
V.N = struct('value', maps{1}.n, 'key', sprintf('num:results_remote/real/group/group_theory_c4.json:%s/n', maps{1}.json_key), ...
    'same_in_all_maps', all(cellfun(@(m) m.n == maps{1}.n, maps)));
V.codes = struct('crossnobis', 'M2', 'correlation', 'M1', 'ruling', 'S1 MJ2 + S1-A1 (codes kept for source-searchlight maps)');
V.scale = struct('lut', 'DIV (v3 figlib DIV_STOPS, 256 entries)', 'clim', [-lim lim], 'ticks', tk, 'extend', 'both', ...
    'display_constant', 'cfg figS7_clim_t (S0 D5)', 'max_abs_t_shown', max(supra));
V.beyond_limits = struct('n', n_beyond, 'of', numel(supra), 'frac', n_beyond / numel(supra), ...
    'shown_as', sprintf('%d of %s', n_beyond, fmt_int(numel(supra))), 'key', 'NEEDS_KEY', ...
    'rule', sprintf('|t| > %g over the shown vertex-maps (|t| >= threshold, 26 maps)', lim));
V.mask = 'colour where |t| >= the cluster-forming t (threshold_t of the map), drawn at the 0.5 iso-line of the interpolated indicator';
V.cluster_rule = sprintf('solid ink 0.6 pt = FWER p < %g (all such clusters); dashed = the largest cluster where all p >= %g; 0.5 iso-line of the interpolated cluster indicator', alpha, alpha);
V.alpha = struct('value', alpha, 'key', 'cfg:stats/alpha/value', 'shown_as', mv4_fmt(alpha));
V.view = 'lh and rh lateral, fsaverage inflated surface (163,842 vertices), orthographic';
V.size_mm = [L.W L.H];
V.annotations = ann;
V.p_format = struct('rule', 'p printed as a decimal with 2 significant digits of the keyed value', ...
    'n_fraction_rewritten', n_frac, 'source', 'CHK-FIG stage 1A F3');
nums{end + 1} = numrec('alpha', alpha, strjoin(keylab, '; '), 'cfg:stats/alpha/value', 'config_A.json', 'stats/alpha/value');
nums{end + 1} = numrec('vertex-maps beyond +-6', n_beyond, V.beyond_limits.shown_as, 'NEEDS_KEY', 'theory_c4_maps.npz', '<dist>_C_Lxx_t');
V.numbers = nums;
V.cfg_constants = {struct('name', 'figS7_clim_t', 'value', lim, 'use', 'colour limits with extend triangles (S0 D5)'), ...
    struct('name', 'lw_outline', 'value', C.lw_outline, 'use', 'cluster outlines (pt)'), ...
    struct('name', 'dash', 'value', C.dash, 'use', 'dashed outline (pt)')};
V.layout_source = 'v3 figures/code/figS7.py LAYOUT (same mm positions)';
V.text_on_panel = [{'M2', 'M1', 'left', 'right', 'HuBERT', 'layer'}, cellfun(@(s) strrep(s, 'C_L', 'L'), layers, 'UniformOutput', false), ...
    cellfun(@(a) a.text, ann, 'UniformOutput', false), v4_fmt_ticks(tk), {'t'}];
V.tiles = tiles;
readme = {'# FigS7: HuBERT whole-cortex maps (map package, EXEC-FIG)', '', ['- **Quantity.** ' V.quantity '.'], ...
    ['- **Definition.** ' V.definition], ...
    sprintf('- **Scale.** DIV +-%g t with extend triangles (display constant); %s shown vertex-maps beyond (NEEDS_KEY).', lim, V.beyond_limits.shown_as), ...
    ['- **Outlines.** ' V.cluster_rule '.'], ...
    '- **Annotations.** v3 format, p as a decimal with 2 significant digits; keys `num:results_remote/real/group/group_theory_c4.json:<dist>/<layer>/window_[50, 250]/clusters/<i>/{n_nodes,p_fwer}`.', ...
    '- **Data.** `real/results/group/theory_c4_maps.npz`, `group_theory_c4.json` via `figures/matlab_v4/work/v4/figS7_inputs.mat`.'};
prov = mv4_prov(fullfile(P.code, 'v4_figS7.m'), [{inp, ejf}, G.files], t0);
out = v4_pkg_write(spec, V, readme, prov);
disp(out);
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);
end

function s = fmt_int(n)
s = regexprep(sprintf('%d', n), '(\d)(?=(\d{3})+$)', '$1,');
end
