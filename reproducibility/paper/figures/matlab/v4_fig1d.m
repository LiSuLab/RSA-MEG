function v4_fig1d()
% V4_FIG1D  Package $F/maps/Fig1d (MAP_SPEC_V4 r4 section 2.1): group topographies at 100 ms, three maps, each with its
% own scale and N: gradiometers = mean over the listeners of each listener's pair RMS sqrt((g1^2 + g2^2)/2) (fT/cm),
% magnetometers = group-mean field (fT), EEG = group-mean potential, average reference (uV). Built on fig1d_proto.m
% (passed CHK-FIG round 2). Changes: 88 x 42 mm; the shared sentence title is dropped (one header "100 ms" and one
% title per map); N labels 6 pt; values.json carries the WN section 3 EEG wording and the synthesis section 4
% head-position sentence; 4 x 4 mm letter zone. Input: work/topo_inputs.mat, work/export_inputs.json.
t0 = mv4_utc();
P = mv4_setup();
S = mv4_style();
inp = fullfile(P.work, 'topo_inputs.mat');
inj = fullfile(P.work, 'export_inputs.json');
T = load(inp);
i100 = double(T.i100_1based);
t100 = round(double(T.t100_s) * 1000);
assert(abs(double(T.t100_s) - 0.100) < 1e-9, 'sample nearest 100 ms is not 100 ms');
chg = cellstr(T.ch_grad);
[stems, p1, p2] = mv4_grad_pairs(chg);
posg = double(T.pos_grad_mm);
assert(max(abs(posg(p1, :) - posg(p2, :)), [], 'all') < 1e-6);
pos_site = posg(p1, :);
evpp = double(T.ev_pp_grad);                                          % listeners x 204 x time
rms_pp = sqrt((evpp(:, p1, :) .^ 2 + evpp(:, p2, :) .^ 2) / 2) * 1e13;  % T/m -> fT/cm
grad = squeeze(mean(rms_pp(:, :, i100), 1)); grad = grad(:);
mag = double(T.topo100_mag(:)) * 1e15;
eeg = double(T.topo100_eeg(:)) * 1e6;
che = cellstr(T.ch_eeg);
Lg = mv4_topo_layout(stems, pos_site, 1.04);
Lm = mv4_topo_layout(cellstr(T.ch_mag), double(T.pos_mag_mm), 1.04);
Le = mv4_topo_layout(che, double(T.pos_eeg_mm), 1.04);
% the passed prototype values must be reproduced exactly (same inputs, same code path)
PV = load(fullfile(P.work, 'fig1d_values.mat'));
assert(isequal(PV.vals.grad.values, grad) && isequal(PV.vals.mag.values, mag) && isequal(PV.vals.eeg.values, eeg), ...
    'map values differ from the passed prototype');
ng = numel(cellstr(T.subjects_grad)); nm = numel(cellstr(T.subjects_mag)); ne = numel(cellstr(T.subjects_eeg));
assert(size(evpp, 1) == ng);
% ---------------- EEG wording (WN section 3) and head positions (synthesis section 4), from the data
[emax, imax] = max(eeg);
i002 = find(strcmp(che, 'EEG002'));
assert(numel(i002) == 1 && eeg(i002) < 0, 'EEG002 is not negative at 100 ms');
eeg_sentence = sprintf(['grand-average EEG (average reference) at %d ms, positive over right fronto-temporal and right ' ...
    'central electrodes (maximum %s, +%.3f %sV) and negative over left posterior electrodes and frontopolar EEG002.'], ...
    t100, che{imax}, emax, char(181));
EJ = jsondecode(fileread(inj));
HF = EJ.group_average_formation;
wf = fieldnames(HF.within_listener_max_pairwise_mm);
wl = cellfun(@(f) HF.within_listener_max_pairwise_mm.(f), wf);
assert(numel(wl) == HF.n_listeners);
head_sentence = sprintf(['Head positions were used as recorded in each run; across all %d runs, head origins in device ' ...
    'coordinates spanned at most %.1f mm (%.1f mm between listener means; %.1f%s%.1f mm within a listener)'], ...
    HF.n_runs_all, HF.max_pairwise_head_origin_distance_all_runs_mm, HF.max_pairwise_distance_between_listener_mean_head_origins_mm, ...
    min(wl), char(8211), max(wl));
% ---------------- package
d = 24; gap = 5; x0 = 3; top = 10.0; W = 88; H = 42;
assert(abs(2 * x0 + 3 * d + 2 * gap - W) < 1e-9);
spec = v4_pkg_new('Fig1d', W, H);
facets = { ...
    struct('key', 'grad', 'title', 'gradiometers (pair RMS)', 'L', Lg, 'v', grad, 'kind', 'seq', 'unit', 'fT/cm', 'n', ng, 'nkey', 'num:results_remote/real/group/group_sensor.json:n_meg'), ...
    struct('key', 'mag', 'title', 'magnetometers', 'L', Lm, 'v', mag, 'kind', 'div', 'unit', 'fT', 'n', nm, 'nkey', 'num:results_remote/real/group/group_sensor.json:n_meg'), ...
    struct('key', 'eeg', 'title', 'EEG', 'L', Le, 'v', eeg, 'kind', 'div', 'unit', [char(181) 'V'], 'n', ne, 'nkey', 'num:results_remote/real/group/group_sensor.json:n_eeg')};
spec = mv4_spec_text(spec, W / 2, 0.5, sprintf('%d ms', t100), 'size', S.fs_label, 'va', 'top', 'weight', 'bold');
nums = {};
maps = struct();
for j = 1:3
    f = facets{j};
    x = x0 + (j - 1) * (d + gap);
    if strcmp(f.kind, 'seq')
        clim_ = [0 max(f.v)]; cmap = S.cmap_seq; tk = [0 mv4_floor_sig(clim_(2))];
    else
        m = max(abs(f.v)); clim_ = [-m m]; cmap = S.cmap_div; tk = [-mv4_floor_sig(m) 0 mv4_floor_sig(m)];
    end
    assert(isequal(clim_, PV.vals.(f.key).clim), 'colour limits differ from the prototype');
    [out, spec] = mv4_topo_plot(spec, [x, top, d, d], f.L, f.v, struct('cmap', cmap, 'clim', clim_, 'diam_mm', d), f.key);
    k_img = find(cellfun(@(it) strcmp(it.type, 'image'), spec.items), 1, 'last');
    spec.items{k_img}.file = ['rasters/' spec.stem '__' f.key '.png'];
    assert(exist(fullfile(spec.pkg_dir, spec.items{k_img}.file), 'file') == 2);
    % MATLAB imwrite stores a tIME chunk, so file md5s differ between runs: compare the decoded pixels instead
    assert(isequal(imread(fullfile(spec.pkg_dir, spec.items{k_img}.file)), imread(PV.vals.(f.key).raster.file)), ...
        'raster pixels differ from the passed prototype (%s)', f.key);
    spec = mv4_spec_text(spec, x + d / 2, top - 3.1, f.title, 'size', S.fs_label, 'va', 'bottom');
    spec = mv4_spec_text(spec, x + d / 2, top - 0.6, sprintf('N = %d', f.n), 'size', S.fs_tick, 'color', S.ink2, 'va', 'bottom');
    spec = v4_spec_colorbar(spec, [x + 2, top + d + 0.9, d - 7, 1.3], cmap, clim_, tk, v4_fmt_ticks(tk), f.unit, 'h', 'none', [], f.key);
    spec.items{end}.label_side = 'right';
    maps.(f.key) = struct('title', f.title, 'unit', f.unit, 'clim', clim_, 'ticks', tk, 'N', f.n, 'N_key', f.nkey, ...
        'raster', out.raster.file, 'raster_md5', out.raster.md5, 'raster_px', out.raster.px, 'raster_dpi', out.raster.dpi, ...
        'grid_nan_inside_outline', out.n_grid_nan_inside_outline, 'grid_range', out.grid_range, 'data_range', out.data_range, ...
        'map_box_mm', [x top d d], 'sensor_xy_mm', out.sensor_xy_mm, 'labels', {f.L.label(:)'}, 'values', f.v);
    nums{end + 1} = numrec(sprintf('%s N', f.key), f.n, sprintf('N = %d', f.n), f.nkey, 'real/results/group/group_sensor.json', ...
        ternary(strcmp(f.nkey, 'num:results_remote/real/group/group_sensor.json:n_meg'), 'n_meg', 'n_eeg')); %#ok<AGROW>
    nums{end + 1} = numrec(sprintf('%s colour limit', f.key), clim_(2), strjoin(v4_fmt_ticks(tk), ' / '), 'NEEDS_KEY', ...
        'checkers_local/CHK-FIG/chk_fig1d.json', ternary(strcmp(f.key, 'grad'), 'grad_mean_of_rms_range_fT_cm[1]', ...
        ternary(strcmp(f.key, 'mag'), 'mag_range_fT (max |value|)', 'eeg_range_uV (max |value|)'))); %#ok<AGROW>
end
nums{end + 1} = numrec('map latency (gradiometer group GFP peak)', t100, sprintf('%d ms', t100), 'chk.fig.fig1d.gfp_peak_ms.mean_of_rms', '', '');
nums{end + 1} = numrec(sprintf('EEG maximum (%s)', che{imax}), emax, 'values.json note', 'NEEDS_KEY', 'checkers_local/CHK-FIG/chk_fig1d.json', 'eeg_range_uV[1]');
nums{end + 1} = numrec('runs', HF.n_runs_all, 'values.json note', 'chk.fig.maxwell.n_runs', '', '');
nums{end + 1} = numrec('head origin spread, all runs (mm)', HF.max_pairwise_head_origin_distance_all_runs_mm, 'values.json note', 'chk.fig.maxwell.all_runs_max_pairwise_head_origin_mm', '', '');
nums{end + 1} = numrec('head origin spread between listener means (mm)', HF.max_pairwise_distance_between_listener_mean_head_origins_mm, 'values.json note', 'chk.fig.maxwell.listener_means_max_pairwise_mm', '', '');
nums{end + 1} = numrec('head origin spread within a listener, min (mm)', min(wl), 'values.json note', 'chk.fig.maxwell.within_listener_max_pairwise_mm.min', '', '');
nums{end + 1} = numrec('head origin spread within a listener, max (mm)', max(wl), 'values.json note', 'chk.fig.maxwell.within_listener_max_pairwise_mm.max', '', '');
V = struct();
V.panel_id = 'Fig1d'; V.family = 'A';
V.quantity = sprintf('group topographies at %d ms: gradiometer pair RMS (fT/cm), magnetometer field (fT), EEG potential (%sV)', t100, char(181));
V.definition = struct( ...
    'grad', sprintf(['mean over the N = %d listeners of each listener''s gradiometer pair RMS, sqrt((g1^2 + g2^2)/2) of the two ' ...
        'planar gradiometers at each of the 102 sites, of the listener''s word-averaged evoked field at %d ms; fT/cm'], ng, t100), ...
    'mag', sprintf('grand-average magnetometer field at %d ms (N = %d); fT; symmetric limits at max |value|', t100, nm), ...
    'eeg', [eeg_sentence sprintf(' N = %d; symmetric limits at max |value|.', ne)]);
V.N = struct('grad', ng, 'mag', nm, 'eeg', ne, 'keys', struct('grad', 'num:results_remote/real/group/group_sensor.json:n_meg', 'mag', 'num:results_remote/real/group/group_sensor.json:n_meg', 'eeg', 'num:results_remote/real/group/group_sensor.json:n_eeg'));
V.scale = struct('grad', maps.grad.clim, 'mag', maps.mag.clim, 'eeg', maps.eeg.clim, 'lut', 'grad SEQ_BLUE; mag, eeg DIV (v3 figlib, 256 entries)', ...
    'extend', 'none', 'shared_with', 'none (one scale per map)');
V.view = 'top view, nose up; azimuthal-equidistant projection; head outline 1.04 x outermost sensor; colour inside the outline only';
V.size_mm = [W H];
V.text_on_panel = [{sprintf('%d ms', t100)}, cellfun(@(f) f.title, facets, 'UniformOutput', false), ...
    cellfun(@(f) sprintf('N = %d', f.n), facets, 'UniformOutput', false), cellfun(@(f) f.unit, facets, 'UniformOutput', false)];
V.numbers = nums;
V.cfg_constants = {};
V.display_notes = {sprintf('The three maps share the latency %d ms, the gradiometer group GFP peak; each map has its own colour scale.', t100), ...
    ['EEG: ' eeg_sentence], [head_sentence '.']};
V.maps = maps;
V.checks = struct('values_equal_prototype', true, 'raster_pixels_equal_prototype', true, 'eeg_argmax_channel', che{imax}, ...
    'eeg002_value_uV', eeg(i002), 'eeg_argmin_channel', che{find(eeg == min(eeg), 1)});
readme = {'# Fig1d: group topographies at 100 ms (map package, EXEC-FIG)', '', ...
    ['- **Gradiometers.** ' V.definition.grad '.'], ['- **Magnetometers.** ' V.definition.mag '.'], ['- **EEG.** ' V.definition.eeg], ...
    sprintf('- **N.** %d / %d / %d (`num:results_remote/real/group/group_sensor.json:n_meg`, `num:results_remote/real/group/group_sensor.json:n_meg`, `num:results_remote/real/group/group_sensor.json:n_eeg`).', ng, nm, ne), ...
    '- **Scales.** One per map; colour limits are NEEDS_KEY (values.json numbers).', ...
    ['- **Head positions.** ' head_sentence '.'], ...
    '- **Data.** `real/results/group/sensor_searchlight_and_topo.npz` (8658a8b99a1f3eb5594d3a7b5b3ecd61) via `figures/matlab_v4/work/topo_inputs.mat`; run list `work/export_inputs.json`.', ...
    '- **Drawing.** MATLAB R2025b + FieldTrip 20251218 (ft_plot_topo, natural-neighbour) compute; `mv4_compose.py draw_spec` places the lossless rasters and vector items.'};
prov = mv4_prov(fullfile(P.code, 'v4_fig1d.m'), {inp, inj, fullfile(P.work, 'fig1d_values.mat')}, t0);
o = v4_pkg_write(spec, V, readme, prov);
disp(o);
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);
end

function y = ternary(c, a, b)
if c, y = a; else, y = b; end
end
