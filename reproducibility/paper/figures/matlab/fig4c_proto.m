function fig4c_proto()
% FIG4C_PROTO  Fig 4c prototype: gradiometer sensor searchlight, A1 in H1 (group-mean partial rho per site),
% sites of the significant cluster(s) marked (plan v4 1.4 c; group_sensor_sl.json grad/A1/H1).
t0 = mv4_utc();
P = mv4_setup();
S = mv4_style();
inp = fullfile(P.work, 'topo_inputs.mat');
T = load(inp);
R = struct();
chg = cellstr(T.ch_grad);
[stems, p1, p2] = mv4_grad_pairs(chg);
posg = double(T.pos_grad_mm);
v = double(T.ssl_grad_A1_H1_mean(:));
tt = double(T.ssl_grad_A1_H1_t(:));
R.sign_mean_equals_sign_t = all(sign(v) == sign(tt));
R.pair_values_identical = isequal(v(p1), v(p2));
assert(R.pair_values_identical, 'the two gradiometers of a site do not share the searchlight value');
vs = v(p1);
alpha = double(T.alpha);
pc = double(T.ssl_cluster_p(:));
nodes1 = T.ssl_cluster_nodes1;
sig = find(pc < alpha);
in_cl = false(numel(chg), 1);
for k = sig(:)'
    nd = double(nodes1{k}); in_cl(nd) = true;
end
hl = in_cl(p1) | in_cl(p2);
R.alpha = alpha;
R.n_significant_clusters = numel(sig);
R.cluster_p = pc(sig)';
R.cluster_n_gradiometers = double(T.ssl_cluster_n(sig))';
R.n_gradiometers_marked = sum(in_cl);
R.n_sites_marked = sum(hl);
R.all_marked_sites_complete_pairs = all(in_cl(p1(hl)) & in_cl(p2(hl)));
% left / midline / right split of the marked sites by device x (lead decision MINOR-3: midline = |x| <= 0.1 mm;
% positions are stored in single precision, so 0.1 mm is compared with a 1e-4 mm tolerance)
xs = posg(p1, 1);
assert(max(abs(posg(p1, 1) - posg(p2, 1))) < 1e-6, 'pair x positions differ');
mid = abs(xs) <= 0.1 + 1e-4;
R.split_rule = 'device x of the site: right x > 0.1 mm, midline |x| <= 0.1 mm, left x < -0.1 mm';
R.n_sites_right = sum(hl & ~mid & xs > 0);
R.n_sites_midline = sum(hl & mid);
R.n_sites_left = sum(hl & ~mid & xs < 0);
R.n_gradiometers_right = 2 * R.n_sites_right;
R.n_gradiometers_midline = 2 * R.n_sites_midline;
R.n_gradiometers_left = 2 * R.n_sites_left;
R.midline_sites = stems(hl & mid)';
R.midline_sites_x_mm = xs(hl & mid)';
R.left_sites = stems(hl & ~mid & xs < 0)';
R.left_sites_x_mm = xs(hl & ~mid & xs < 0)';
R.min_abs_x_of_non_midline_marked_sites_mm = min(abs(xs(hl & ~mid)));
assert(R.n_sites_right + R.n_sites_midline + R.n_sites_left == sum(hl));
[~, imax] = max(tt);
R.t_peak_channel = chg{imax};
Lg = mv4_topo_layout(stems, posg(p1, :), 1.04);
d = 38; W = 62; H = 52; x0 = 4; top = 6;
spec = mv4_spec_new('fig4c_proto', W, H);
m = max(abs(vs));
clim_ = [-m m];
[out, spec] = mv4_topo_plot(spec, [x0, top, d, d], Lg, vs, struct('cmap', S.cmap_div, 'clim', clim_, 'diam_mm', d, 'highlight', hl, ...
    'hl_style', 'open', 'hl_size', 2.6, 'marker_size', 1.1), 'ssl');
tk = [-mv4_floor_sig(m) 0 mv4_floor_sig(m)];
spec = mv4_spec_colorbar(spec, [x0 + d + 4, top + 0.18 * d, 1.5, 0.64 * d], S.cmap_div, clim_, tk, ['Group-mean partial ' char(961)], 'v');
win = double(T.ssl_window_ms);
spec = mv4_spec_text(spec, x0 + d / 2, top - 1.2, sprintf('Gradiometer searchlight, A1, %d%s%d ms', win(1), char(8211), win(2)), ...
    'size', S.fs_label, 'va', 'bottom');
lines = {};
for k = sig(:)'
    lines{end + 1} = sprintf('cluster: %d gradiometers (%d sites), p = %s', T.ssl_cluster_n(k), sum(hl), mv4_fmt(str2double(sprintf('%.2g', pc(k))))); %#ok<AGROW>
end
spec = mv4_spec_text(spec, x0 + d / 2, top + d + 1.0, strjoin(lines, newline), 'size', S.fs_tick, 'va', 'top');
files = {mv4_spec_write(spec, struct('provenance', mv4_prov(fullfile(P.code, 'fig4c_proto.m'), {inp}, t0)))};
out.layout = rmfield(Lg, {'outline', 'mask'});
out.figure_mm = [W H];      % placement in the figure (axes_mm: mm from the top-left)
out.layout.outline_circle = Lg.outline{1};
vals.ssl = out;
save(fullfile(P.work, 'fig4c_values.mat'), 'vals', 'R', '-v7');
J.panel = 'Fig 4c prototype (plan v4 1.4 c)';
J.specs = files;
J.outputs = {fullfile(P.out, 'fig4c_proto.{pdf,png}')};
J.checks = R;
J.colour_limits = clim_;
J.layout = rmfield(Lg, {'outline', 'mask', 'label', 'pos2', 'radius'});
J.definitions = struct('colour', 'group-mean partial rho of the A1 model in H1 (sensor_searchlight_and_topo.npz ssl__grad__A1_H1__mean), one value per site (both gradiometers of a site share it)', ...
    'marked', sprintf('sites whose gradiometers belong to a cluster with p_fwer < %g (group_sensor_sl.json grad/A1/H1 clusters)', alpha), ...
    'left_right', sprintf('%d sites right of the midline, %d on it, %d left (%d / %d / %d gradiometers); midline = |device x| <= 0.1 mm (%s)', ...
        R.n_sites_right, R.n_sites_midline, R.n_sites_left, R.n_gradiometers_right, R.n_gradiometers_midline, R.n_gradiometers_left, strjoin(R.midline_sites, ', ')), ...
    'rendering', ['MATLAB/FieldTrip computes; the map is a lossless PNG raster (one pixel per interpolation grid cell, about 670 dpi, exact ' ...
        'colour-table lookup) placed unsampled in the PDF by mv4_compose.py (matplotlib; Flate, no JPEG); outline, sensor dots, rings, ' ...
        'text and colour-bar frame and ticks are vector']);
J.provenance = mv4_prov(fullfile(P.code, 'fig4c_proto.m'), {inp}, t0);
fid = fopen(fullfile(P.out, 'fig4c_proto.json'), 'w'); fwrite(fid, jsonencode(J, 'PrettyPrint', true)); fclose(fid);
disp(jsonencode(R, 'PrettyPrint', true));
end
