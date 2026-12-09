% TEST_INTERP  Compare interpolation choices (cubic vs natural vs v4, all with MNE-style pseudo-points):
% grid range vs data range (overshoot) for the Fig 4c searchlight map and the 100-ms EEG map. Numbers only.
P = mv4_setup(); S = mv4_style();
T = load(fullfile(P.work, 'topo_inputs.mat'));
chg = cellstr(T.ch_grad); [stems, p1, p2] = mv4_grad_pairs(chg); posg = double(T.pos_grad_mm);
Lg = mv4_topo_layout(stems, posg(p1,:), 1.04);
Le = mv4_topo_layout(cellstr(T.ch_eeg), double(T.pos_eeg_mm), 1.04);
vs = double(T.ssl_grad_A1_H1_mean(:)); vs = vs(p1);
ee = double(T.topo100_eeg(:)) * 1e6;
meths = {'cubic', 'natural', 'v4'};
spec = mv4_spec_new('test_interp', 100, 70);
res = {};
for i = 1:3
    m = max(abs(vs));
    [o, spec] = mv4_topo_plot(spec, [3 + (i-1) * 30, 4, 28, 28], Lg, vs, struct('cmap', S.cmap_div, 'clim', [-m m], 'diam_mm', 28, 'interp', meths{i}), ['ssl_' meths{i}]);
    res{end+1} = sprintf('ssl %s: data [%g %g] grid [%g %g]', meths{i}, o.data_range, o.grid_range); %#ok<SAGROW>
    m = max(abs(ee));
    [o, spec] = mv4_topo_plot(spec, [3 + (i-1) * 30, 34, 28, 28], Le, ee, struct('cmap', S.cmap_div, 'clim', [-m m], 'diam_mm', 28, 'interp', meths{i}), ['eeg_' meths{i}]);
    res{end+1} = sprintf('eeg %s: data [%g %g] grid [%g %g]', meths{i}, o.data_range, o.grid_range); %#ok<SAGROW>
end
fprintf('%s\n', res{:});
