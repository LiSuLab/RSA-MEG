function v4_figS2()
% V4_FIGS2  Package $F/maps/FigS2 (MAP_SPEC_V4 r4 section 2.6; re-render of v3 FigS2 with the v4 cortex tiles):
% each listener's whole-cortex C4 map of model A1 (partial rho, crossnobis = M2, mean over the analysis windows
% inside 50-250 ms), lh / rh lateral, no threshold; 3 x 3 listeners; one DIV scale = max |value| over all listeners.
% v3 layout constants (figures/code/figS2.py LAYOUT). Input: work/v4/figS2_inputs.mat (export_inputs_v4.py).
t0 = mv4_utc();
P = mv4_setup();
P4 = v4_paths();
S = mv4_style();
inp = fullfile(P4.w4, 'figS2_inputs.mat');
D = load(inp);
E = jsondecode(fileread(fullfile(P4.w4, 'export_inputs_v4.json')));
G = mv4_fsavg();
per = double(D.per);
subs = reshape(cellstr(D.subjects), 1, []);
ns = numel(subs);
assert(isequal(size(per), [ns 5124]) && ns == E.checks.FigS2.n);
vmax = max(abs(per(:)));
assert(abs(vmax - double(D.vmax)) < 1e-12);
L = struct('W', 180, 'H', 78, 'left', 2.0, 'top', 9.0, 'bw', 25.0, 'bh', 17.0, 'b_gap_h', 0.5, 'col_gap', 3.5, ...
    'row_pitch', 22.5, 'lab_dy', 0.4, 'view_dy', 3.2, 'cb_dx', 2.0, 'cb_w', 1.6, 'cb_h', 30.0);
spec = v4_pkg_new('FigS2', L.W, L.H);
late = {};
ncol = ceil(sqrt(ns));
pair_w = 2 * L.bw + L.b_gap_h;
o = struct('cmap', S.cmap_div, 'clim', [-vmax vmax], 'show_rule', @(x) isfinite(x));
tiles = {};
for i = 1:ns
    r = floor((i - 1) / ncol); c = mod(i - 1, ncol);
    x = L.left + c * (pair_w + L.col_gap);
    y = L.top + r * L.row_pitch;
    [spec, late, trs] = v4_pair(spec, late, G, per(i, :)', o, x, y, L.bw, L.bh, L.b_gap_h, subs{i});
    for k = 1:2, trs{k}.listener = subs{i}; trs{k}.source = sprintf('C4_maps.npz:crossnobis_A1_per_participant[%d]', i - 1); end
    tiles = [tiles trs]; %#ok<AGROW>
    spec = mv4_spec_text(spec, x + L.bw + L.b_gap_h / 2, y + L.bh + L.lab_dy, subs{i}, 'size', S.fs_label, ...
        'weight', 'bold', 'va', 'top');
end
for c = 0:ncol - 1
    labs = {'left', 'right'};
    for k = 1:2
        spec = mv4_spec_text(spec, L.left + c * (pair_w + L.col_gap) + (k - 1) * (L.bw + L.b_gap_h) + L.bw / 2, ...
            L.top - L.view_dy, labs{k}, 'size', S.fs_tick, 'va', 'bottom', 'color', S.ink2);
    end
end
spec.items = [spec.items late];
cx = L.left + ncol * pair_w + (ncol - 1) * L.col_gap + L.cb_dx;
tv = mv4_floor_sig(vmax, 2);
tk = [-tv 0 tv];
spec = v4_spec_colorbar(spec, [cx, L.top + L.row_pitch - (L.cb_h - L.bh) / 2, L.cb_w, L.cb_h], S.cmap_div, [-vmax vmax], ...
    tk, v4_fmt_ticks(tk), ['A1 partial ' char(961) ' (M2)'], 'v', 'none', [], 'partial_rho');
% ---------------- values.json
V = struct();
V.panel_id = 'FigS2'; V.family = 'A';
V.quantity = 'Each listener''s C4 map of model A1 (M2: crossnobis with full normalisation), partial Spearman rho';
V.definition = ['C4 map = partial Spearman rho of model A1 with the frozen covariates, averaged over the analysis ' ...
    'windows inside 50-250 ms, morphed to fsaverage ico4; no threshold.'];
V.N = struct('value', ns, 'key', sprintf('num:results_remote/real/group/group_c4.json:%s', E.checks.FigS2.n_key));
V.subjects = subs;
V.scale = struct('lut', 'DIV (v3 figlib DIV_STOPS, 256 entries)', 'clim', [-vmax vmax], 'ticks', tk, 'extend', 'none', ...
    'rule', 'max |value| over all listeners (one scale)', 'tick_rule', 'end ticks = limit truncated to 2 significant digits');
V.view = 'lh and rh lateral, fsaverage inflated surface (163,842 vertices), orthographic';
V.size_mm = [L.W L.H];
V.check = 'mean over listeners equals C4_maps.npz crossnobis_A1_mean (asserted in export_inputs_v4.py)';
V.n_nan = double(D.n_nan);
V.numbers = {numrec('colour limit', vmax, 'colour-bar ends', 'NEEDS_KEY', 'C4_maps.npz', 'max |crossnobis_A1_per_participant|'), ...
    numrec('end tick', tv, mv4_fmt(tv), 'NEEDS_KEY', 'C4_maps.npz', 'colour limit truncated to 2 significant digits'), ...
    numrec('listeners', ns, 'legend', V.N.key, 'group_c4.json', E.checks.FigS2.n_key)};
V.text_on_panel = [subs, {'left', 'right'}, v4_fmt_ticks(tk), {['A1 partial ' char(961) ' (M2)']}];
V.layout_source = 'v3 figures/code/figS2.py LAYOUT (same mm positions)';
V.tiles = tiles;
readme = {'# FigS2: per-listener A1 searchlight maps (map package, EXEC-FIG)', '', ['- **Quantity.** ' V.quantity '.'], ...
    ['- **Definition.** ' V.definition], ...
    sprintf('- **Scale.** DIV +-%.5f (NEEDS_KEY), ticks +-%g; one scale for all listeners.', vmax, tv), ...
    sprintf('- **N.** %d listeners (`%s`).', ns, V.N.key), ...
    '- **Data.** `real/results/group/C4_maps.npz` (crossnobis_A1_per_participant) via `figures/matlab_v4/work/v4/figS2_inputs.mat`.'};
prov = mv4_prov(fullfile(P.code, 'v4_figS2.m'), [{inp}, G.files], t0);
out = v4_pkg_write(spec, V, readme, prov);
disp(out);
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);
end
