function v4_fig4c()
% V4_FIG4C  Package $F/maps/Fig4c (MAP_SPEC_V4 r4 section 2.5 with S1 m9): gradiometer sensor searchlight, group-mean
% partial rho of model A1 in the H1 window (one value per site; both gradiometers of a site share it), N = 12, with
% rings on the sites of the significant cluster. Built on fig4c_proto.m (passed CHK-FIG round 2); changes: 60 x 50 mm,
% no title, one in-panel label "A1, <window> ms", annotation "<k> of <n> gradiometers, p = <p>", no regional counts
% printed (the right / midline / left split, rule |x| <= 5 mm, goes to values.json), ring width 0.5 pt, 4 x 4 mm
% letter zone. Input: work/topo_inputs.mat (export_inputs.py; stored v3 arrays).
t0 = mv4_utc();
P = mv4_setup();
P4 = v4_paths();
S = mv4_style();
C = v4_cfg();
inp = fullfile(P.work, 'topo_inputs.mat');
T = load(inp);
chg = cellstr(T.ch_grad);
[stems, p1, p2] = mv4_grad_pairs(chg);
posg = double(T.pos_grad_mm);
v = double(T.ssl_grad_A1_H1_mean(:));
tt = double(T.ssl_grad_A1_H1_t(:));
assert(isequal(v(p1), v(p2)), 'the two gradiometers of a site do not share the searchlight value');
assert(all(sign(v) == sign(tt)), 'sign of the mean differs from the sign of t');
vs = v(p1);
alpha = double(T.alpha);
pc = double(T.ssl_cluster_p(:));
nodes1 = T.ssl_cluster_nodes1;
sig = find(pc < alpha);
assert(numel(sig) == 1, 'expected one significant cluster (annotation has one line)');
in_cl = false(numel(chg), 1);
in_cl(double(nodes1{sig})) = true;
hl = in_cl(p1) | in_cl(p2);
assert(all(in_cl(p1(hl)) & in_cl(p2(hl))), 'a marked site has only one gradiometer in the cluster');
xs = posg(p1, 1);
assert(max(abs(posg(p1, 1) - posg(p2, 1))) < 1e-6, 'pair x positions differ');
mid = abs(xs) <= C.midline_mm;
R = struct();
R.n_gradiometers_in_cluster = double(T.ssl_cluster_n(sig));
R.n_gradiometers = numel(chg);
R.cluster_index_0based = sig - 1;
R.cluster_p_fwer = pc(sig);
R.n_cluster_sites = sum(hl);
R.sites = struct('right', sum(hl & ~mid & xs > 0), 'midline', sum(hl & mid), 'left', sum(hl & ~mid & xs < 0));
R.midline_rule = sprintf('|device x| <= %g mm (cfg midline_mm)', C.midline_mm);
R.midline_sites = stems(hl & mid)';
R.midline_sites_x_mm = xs(hl & mid)';
R.min_abs_x_outside_midline_marked_mm = min(abs(xs(hl & ~mid)));
R.max_abs_x_midline_marked_mm = max(abs(xs(hl & mid)));
assert(R.sites.right + R.sites.midline + R.sites.left == R.n_cluster_sites);
assert(R.n_gradiometers_in_cluster == 2 * R.n_cluster_sites);
win = double(T.ssl_window_ms);
% ---------------- package
Lg = mv4_topo_layout(stems, posg(p1, :), 1.04);
W = 60; H = 50; x0 = 4.5; top = 5.0; d = 36;
spec = v4_pkg_new('Fig4c', W, H);
m = max(abs(vs));
clim_ = [-m m];
[out, spec] = mv4_topo_plot(spec, [x0, top, d, d], Lg, vs, struct('cmap', S.cmap_div, 'clim', clim_, 'diam_mm', d, ...
    'highlight', hl, 'hl_style', 'open', 'hl_size', 2.6, 'marker_size', 1.1, 'hl_lw', 0.5), 'ssl');
% mv4_topo_plot writes a relative-path-free item: make the raster path package-relative
k_img = find(cellfun(@(it) strcmp(it.type, 'image'), spec.items));
assert(numel(k_img) == 1);
spec.items{k_img}.file = ['rasters/' spec.stem '__ssl.png'];
assert(exist(fullfile(spec.pkg_dir, spec.items{k_img}.file), 'file') == 2);
tk = [-mv4_floor_sig(m) 0 mv4_floor_sig(m)];
spec = v4_spec_colorbar(spec, [x0 + d + 3.5, top + 0.18 * d, 1.5, 0.64 * d], S.cmap_div, clim_, tk, v4_fmt_ticks(tk), ...
    ['group-mean partial ' char(961)], 'v', 'none', [], 'partial_rho');
lab = sprintf('A1, %d%s%d ms', win(1), char(8211), win(2));
spec = mv4_spec_text(spec, x0 + d / 2, top - 0.6, lab, 'size', S.fs_label, 'va', 'bottom');
ptxt = sprintf('%.2g', R.cluster_p_fwer);
ann = sprintf('%d of %d gradiometers, p = %s', R.n_gradiometers_in_cluster, R.n_gradiometers, ptxt);
spec = mv4_spec_text(spec, x0 + d / 2, top + d + 1.2, ann, 'size', S.fs_tick, 'va', 'top');
% ---------------- values.json
GSL = 'num:results_remote/real/group/group_sensor_sl.json:grad/A1/H1';
srcj = 'real_meg14/results/group/group_sensor_sl.json';
V = struct();
V.panel_id = 'Fig4c'; V.family = 'A';
V.quantity = sprintf('group-mean partial %s of model A1, gradiometer sensor searchlight, %d%s%d ms', char(961), win(1), char(8211), win(2));
V.definition = ['For every gradiometer site, the group mean over the listeners of the A1 partial Spearman ' char(961) ...
    ' of the sensor searchlight in the H1 window (one value per site; both planar gradiometers of a site share it). ' ...
    'Rings mark the sites whose gradiometers form the cluster with FWER p below alpha (sign-flip cluster-mass test).'];
V.N = struct('value', double(T.ssl_n), 'key', r5k([GSL '/n']), 'also', 'real.group_sensor.n_meg');   % full key (CHK-FIG part B)
V.scale = struct('lut', 'DIV (v3 figlib DIV_STOPS, 256 entries)', 'clim', clim_, 'ticks', tk, 'extend', 'none', ...
    'rule', 'symmetric, max |value| over the 102 sites', 'shared_with', 'none');
V.view = 'top view, nose up; azimuthal-equidistant projection of the device sensor positions; head outline 1.04 x outermost sensor';
V.size_mm = [W H];
V.text_on_panel = {lab, ann, ['group-mean partial ' char(961)]};
nums = {};
nums{end + 1} = numrec('window start', win(1), lab, [GSL '/window_ms/0'], srcj, 'grad/A1/H1/window_ms/0');
nums{end + 1} = numrec('window end', win(2), lab, [GSL '/window_ms/1'], srcj, 'grad/A1/H1/window_ms/1');
nums{end + 1} = numrec('gradiometers in the cluster', R.n_gradiometers_in_cluster, ann, sprintf('%s/clusters/%d/n_nodes', GSL, R.cluster_index_0based), srcj, sprintf('grad/A1/H1/clusters/%d/n_nodes', R.cluster_index_0based));
nums{end + 1} = numrec('gradiometers', R.n_gradiometers, ann, [GSL '/n_channels'], srcj, 'grad/A1/H1/n_channels');
nums{end + 1} = numrec('cluster p (FWER)', R.cluster_p_fwer, ann, sprintf('%s/clusters/%d/p_fwer', GSL, R.cluster_index_0based), srcj, sprintf('grad/A1/H1/clusters/%d/p_fwer', R.cluster_index_0based));
nums{end + 1} = numrec('colour limit (max |value|)', m, strjoin(v4_fmt_ticks(tk), ' / '), 'NEEDS_KEY', 'real_meg14/results/group/sensor_searchlight_and_topo.npz', 'ssl__grad__A1_H1__mean (max |value| over sites)');
nums{end + 1} = numrec('cluster sites', R.n_cluster_sites, 'values.json only', 'chk.fig.fig4c.n_cluster_sites', '', '');
nums{end + 1} = numrec('cluster sites right of the midline', R.sites.right, 'values.json only', 'chk.fig.fig4c.sites.right', '', '');
nums{end + 1} = numrec('cluster sites on the midline', R.sites.midline, 'values.json only', 'chk.fig.fig4c.sites.midline', '', '');
nums{end + 1} = numrec('cluster sites left of the midline', R.sites.left, 'values.json only', 'chk.fig.fig4c.sites.left', '', '');
V.numbers = nums;
V.cfg_constants = {struct('name', 'midline_mm', 'value', C.midline_mm, 'use', 'midline rule |x| <= 5 mm for the side split (values.json only)')};
V.display_notes = {sprintf(['Colour: group-mean partial %s of model A1 at each gradiometer site, %d%s%d ms (N = %d). ' ...
    'Rings: the %d sites of the cluster (%d of %d gradiometers, FWER p = %s).'], char(961), win(1), char(8211), win(2), ...
    double(T.ssl_n), R.n_cluster_sites, R.n_gradiometers_in_cluster, R.n_gradiometers, ptxt), ...
    sprintf(['Right fronto-temporal sensors: %d of %d cluster sites lie right of the midline, %d on it and %d left ' ...
    '(midline = |x| <= %g mm in device coordinates).'], R.sites.right, R.n_cluster_sites, R.sites.midline, R.sites.left, C.midline_mm)};
V.counts = R;
V.checks = struct('topo_grid_nan_inside_outline', out.n_grid_nan_inside_outline, 'grid_range', out.grid_range, ...
    'data_range', out.data_range, 'n_sites', numel(vs), 'raster_px', out.raster.px, 'raster_dpi', out.raster.dpi);
V.sensor_xy_mm = out.sensor_xy_mm; V.highlight = hl; V.site_labels = stems(:)'; V.site_values = vs;
V.map_box_mm = [x0 top d d];
readme = {'# Fig4c: gradiometer sensor searchlight, A1 (map package, EXEC-FIG)', '', ...
    ['- **Quantity.** ' V.quantity '.'], ['- **Definition.** ' V.definition], ...
    sprintf('- **N.** %d listeners (`%s`).', double(T.ssl_n), r5k([GSL '/n'])), ...
    sprintf('- **Scale.** DIV, symmetric at max |value| = %.6g (NEEDS_KEY); ticks %s.', m, strjoin(v4_fmt_ticks(tk), ' / ')), ...
    sprintf('- **Cluster.** %s; side split in values.json only (rule |x| <= %g mm).', ann, C.midline_mm), ...
    ['- **Data.** `real_meg14/results/group/sensor_searchlight_and_topo.npz` (' mv4_md5(fullfile(P.V, 'real_meg14', 'results', 'group', 'sensor_searchlight_and_topo.npz')) ') and `group_sensor_sl.json` (' mv4_md5(fullfile(P.V, 'real_meg14', 'results', 'group', 'group_sensor_sl.json')) ') via `figures/matlab_v4/work_m14/topo_inputs.mat`.'], ...
    '- **Drawing.** MATLAB R2025b + FieldTrip 20251218 compute; `mv4_compose.py draw_spec` places the lossless raster and vector items.'};
prov = mv4_prov(fullfile(P.code, 'v4_fig4c.m'), {inp}, t0);
o = v4_pkg_write(spec, V, readme, prov);
disp(o); disp(jsonencode(R));
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', r5k(key), 'values_file', values_file, 'field', field);
end
