function fig1d_proto()
% FIG1D_PROTO  Fig 1d prototype: group-average evoked topographies at 100 ms (gradiometer pair RMS,
% magnetometers, EEG), plan v4 section 1.1 d and section 4.1 fix A, drawn with FieldTrip in MATLAB.
% Input: work/topo_inputs.mat (export_inputs.py; stored v3 arrays, real/results/group/sensor_searchlight_and_topo.npz).
t0 = mv4_utc();
P = mv4_setup();
S = mv4_style();
inp = fullfile(P.work, 'topo_inputs.mat');
T = load(inp);
i100 = double(T.i100_1based);
assert(abs(double(T.t100_s) - 0.100) < 1e-9, 'sample nearest 100 ms is not 100 ms');
R = struct();

% ---------- gradiometers: pair RMS (variant: of the grand-average field; primary: per listener, then averaged) ----------
chg = cellstr(T.ch_grad);
[stems, p1, p2] = mv4_grad_pairs(chg);
posg = double(T.pos_grad_mm);
R.grad_pair_position_maxdiff_mm = max(abs(posg(p1, :) - posg(p2, :)), [], 'all');
assert(R.grad_pair_position_maxdiff_mm < 1e-6);
pos_site = posg(p1, :);
g = double(T.topo100_grad(:));
rms_ga = sqrt((g(p1) .^ 2 + g(p2) .^ 2) / 2) * 1e13;                 % T/m -> fT/cm
% FieldTrip cross-check of the pairing: ft_combineplanar ('sum' = sqrt(g1^2 + g2^2)) / sqrt(2)
try
    tl = []; tl.label = chg; tl.avg = g; tl.time = double(T.t100_s); tl.dimord = 'chan_time';
    cc = []; cc.method = 'sum'; cc.feedback = 'no';
    cmb = ft_combineplanar(cc, tl);
    cst = cellfun(@(s) s(1:end-6), cmb.label, 'UniformOutput', false);   % 'MEG0112+0113' -> 'MEG011'
    [a, b] = match_str(stems, cst);
    R.ft_combineplanar_n_matched = numel(a);
    R.ft_combineplanar_maxdiff_fT_cm = max(abs(cmb.avg(b) / sqrt(2) * 1e13 - rms_ga(a)));
catch err
    R.ft_combineplanar_error = err.message;
end
% primary (lead decision MINOR-1): mean over listeners of each listener's pair RMS (N = 12)
evpp = double(T.ev_pp_grad);                                         % listeners x 204 x time
rms_pp = sqrt((evpp(:, p1, :) .^ 2 + evpp(:, p2, :) .^ 2) / 2) * 1e13; % listeners x 102 x time
rms_mean = squeeze(mean(rms_pp(:, :, i100), 1));
rms_mean = rms_mean(:);
cc_ = corrcoef(rms_ga, rms_mean); R.grad_corr_rmsOfGA_vs_meanOfRMS_100ms = cc_(1, 2);
% group peak latency (GFP over sites of the pair-RMS), 50-200 ms
tms = double(T.times_s(:)) * 1000;
w = tms >= 50 & tms <= 200;
evga = double(T.ev_ga_grad);
rmsga_t = sqrt((evga(p1, :) .^ 2 + evga(p2, :) .^ 2) / 2);
gfp_ga = sqrt(mean(rmsga_t .^ 2, 1));
gfp_mean = sqrt(mean(squeeze(mean(rms_pp, 1)) .^ 2, 1));
[~, k1] = max(gfp_ga(w)); tw = tms(w); R.peak_ms_gfp_of_rmsGA_50_200 = tw(k1);
[~, k2] = max(gfp_mean(w)); R.peak_ms_gfp_of_meanRMS_50_200 = tw(k2);

% ---------- layouts (FieldTrip) ----------
Lg = mv4_topo_layout(stems, pos_site, 1.04);
chm = cellstr(T.ch_mag);
posm = double(T.pos_mag_mm);
mst = cellfun(@(s) s(1:end-1), chm, 'UniformOutput', false);
[a, b] = match_str(stems, mst);
R.mag_vs_gradsite_position_maxdiff_mm = max(abs(pos_site(a, :) - posm(b, :)), [], 'all');
Lm = mv4_topo_layout(chm, posm, 1.04);
che = cellstr(T.ch_eeg);
pose = double(T.pos_eeg_mm);
Le = mv4_topo_layout(che, pose, 1.04);
mag = double(T.topo100_mag(:)) * 1e15;                                % T -> fT
eeg = double(T.topo100_eeg(:)) * 1e6;                                 % V -> uV
% EEG wording (WN section 3; R2-MINOR-1, stage 1): sentence built from the data below
[~, ord] = sort(eeg, 'descend');
qe = pose - Le.sphere_centre_mm(:)';
R.eeg100_top5_positive_channels = che(ord(1:5))';
R.eeg100_top5_values_uV = eeg(ord(1:5))';
R.eeg100_top5_mean_position_sphere_centred_mm_xyz = mean(qe(ord(1:5), :), 1);
R.eeg100_max_uV = max(eeg); R.eeg100_min_uV = min(eeg);
[emax, imax] = max(eeg);
i002 = find(strcmp(che, 'EEG002'));
assert(numel(i002) == 1 && eeg(i002) < 0, 'EEG002 is not negative at 100 ms');
eeg_sentence = sprintf(['grand-average EEG (average reference) at %d ms, positive over right fronto-temporal and right ' ...
    'central electrodes (maximum %s, +%.3f %sV) and negative over left posterior electrodes and frontopolar EEG002.'], ...
    round(1000 * double(T.t100_s)), che{imax}, emax, char(181));

% ---------- head-position facts (computed by export_inputs.py from every run's dev_head_t) ----------
EJ = jsondecode(fileread(fullfile(P.work, 'export_inputs.json')));
HF = EJ.group_average_formation;
wf = fieldnames(HF.within_listener_max_pairwise_mm);
wl = cellfun(@(f) HF.within_listener_max_pairwise_mm.(f), wf);
assert(numel(wl) == HF.n_listeners);
head_sentence = sprintf(['Head positions were used as recorded in each run; across all %d runs, head origins in device ' ...
    'coordinates spanned at most %.1f mm (%.1f mm between listener means; %.1f%s%.1f mm within a listener)'], ...
    HF.n_runs_all, HF.max_pairwise_head_origin_distance_all_runs_mm, HF.max_pairwise_distance_between_listener_mean_head_origins_mm, ...
    min(wl), char(8211), max(wl));
R.head_positions = struct('legend_sentence', head_sentence, ...
    'max_pairwise_head_origin_distance_all_runs_mm', HF.max_pairwise_head_origin_distance_all_runs_mm, ...
    'max_pairwise_distance_between_listener_mean_head_origins_mm', HF.max_pairwise_distance_between_listener_mean_head_origins_mm, ...
    'n_runs_all', HF.n_runs_all, 'n_listeners', HF.n_listeners, ...
    'run1_only_max_pairwise_head_origin_distance_mm_label', 'run 1 only (excluded from the legend)', ...
    'run1_only_max_pairwise_head_origin_distance_mm', HF.run1_only_max_pairwise_head_origin_distance_mm);

% ---------- figure (spec for mv4_compose.py) ----------
d = 24; gap = 5; x0 = 3; top = 9.5; W = x0 * 2 + 3 * d + 2 * gap; H = top + d + 10;
spec = mv4_spec_new('fig1d_proto', W, H);
ng = numel(cellstr(T.subjects_grad));
assert(size(evpp, 1) == ng, 'per-listener gradiometer count differs from subjects_grad');
facets = { ...
    struct('key', 'grad', 'title', 'Gradiometers', 'L', Lg, 'v', rms_mean, 'kind', 'seq', 'unit', 'fT/cm (pair RMS)', 'n', ng), ...
    struct('key', 'mag', 'title', 'Magnetometers', 'L', Lm, 'v', mag, 'kind', 'div', 'unit', 'fT', 'n', numel(cellstr(T.subjects_mag))), ...
    struct('key', 'eeg', 'title', 'EEG', 'L', Le, 'v', eeg, 'kind', 'div', 'unit', [char(181) 'V'], 'n', numel(cellstr(T.subjects_eeg)))};
vals = struct();
for j = 1:3
    f = facets{j};
    x = x0 + (j - 1) * (d + gap);
    if strcmp(f.kind, 'seq')
        clim_ = [0 max(f.v)]; cmap = S.cmap_seq; tk = [0 mv4_floor_sig(clim_(2))];
    else
        m = max(abs(f.v)); clim_ = [-m m]; cmap = S.cmap_div; tk = [-mv4_floor_sig(m) 0 mv4_floor_sig(m)];
    end
    o = struct('cmap', cmap, 'clim', clim_, 'diam_mm', d);
    [out, spec] = mv4_topo_plot(spec, [x, top, d, d], f.L, f.v, o, f.key);
    spec = mv4_spec_text(spec, x + d / 2, top - 2.6, f.title, 'size', S.fs_label, 'va', 'bottom');
    spec = mv4_spec_text(spec, x + d / 2, top - 0.4, sprintf('N = %d', f.n), 'size', S.fs_small, 'color', S.ink2, 'va', 'bottom');
    spec = mv4_spec_colorbar(spec, [x + 3, top + d + 1.2, d - 6, 1.3], cmap, clim_, tk, f.unit, 'h');
    out.layout = rmfield(f.L, {'outline', 'mask'});
    out.layout.outline_circle = f.L.outline{1};
    out.title = f.title; out.unit = f.unit; out.ticks = tk; out.n = f.n;
    out.figure_mm = [W H];   % placement in the figure (axes_mm: mm from the top-left)
    vals.(f.key) = out;
end
spec = mv4_spec_text(spec, x0, 2.0, sprintf('Group-average evoked field, %d ms after word onset', round(double(T.t100_s) * 1000)), ...
    'ha', 'left', 'size', S.fs_label);
files = {mv4_spec_write(spec, struct('provenance', mv4_prov(fullfile(P.code, 'fig1d_proto.m'), {inp, fullfile(P.work, 'export_inputs.json')}, t0)))};

% ---------- variant (not primary): gradiometers as the pair RMS of the grand-average field ----------
spec = mv4_spec_new('fig1d_grad_variant_rms_of_grand_average', x0 * 2 + d, H);
clim_ = [0 max(rms_ga)];
[outv, spec] = mv4_topo_plot(spec, [x0, top, d, d], Lg, rms_ga, struct('cmap', S.cmap_seq, 'clim', clim_, 'diam_mm', d), 'grad');
spec = mv4_spec_text(spec, x0 + d / 2, top - 2.6, 'Gradiometers', 'size', S.fs_label, 'va', 'bottom');
spec = mv4_spec_text(spec, x0 + d / 2, top - 0.4, 'RMS of the grand average', 'size', S.fs_small, 'color', S.ink2, 'va', 'bottom');
spec = mv4_spec_colorbar(spec, [x0 + 3, top + d + 1.2, d - 6, 1.3], S.cmap_seq, clim_, [0 mv4_floor_sig(clim_(2))], 'fT/cm (pair RMS)', 'h');
files{end + 1} = mv4_spec_write(spec, struct('provenance', mv4_prov(fullfile(P.code, 'fig1d_proto.m'), {inp, fullfile(P.work, 'export_inputs.json')}, t0)));
outv.figure_mm = [x0 * 2 + d, H];
vals.grad_variant_rms_of_grand_average = outv;

save(fullfile(P.work, 'fig1d_values.mat'), 'vals', 'R', '-v7');
J.panel = 'Fig 1d prototype (plan v4 1.1 d, 4.1 fix A)';
J.specs = files;
J.outputs = cellfun(@(f) fullfile(P.out, [erase(f(find(f == filesep, 1, 'last') + 1:end), '.json') '.{pdf,png}']), files, 'UniformOutput', false);
J.checks = R;
J.layouts = struct('grad', rmfield(Lg, {'outline', 'mask', 'label', 'pos2', 'radius'}), ...
    'mag', rmfield(Lm, {'outline', 'mask', 'label', 'pos2', 'radius'}), 'eeg', rmfield(Le, {'outline', 'mask', 'label', 'pos2', 'radius'}));
J.colour_limits = struct('grad', vals.grad.clim, 'mag', vals.mag.clim, 'eeg', vals.eeg.clim, 'grad_variant_rms_of_grand_average', outv.clim);
J.definitions = struct( ...
    'grad', sprintf(['mean over the N = %d listeners of each listener''s gradiometer pair RMS, sqrt((g1^2+g2^2)/2) of the two planar ' ...
        'gradiometers at each of the 102 sites, of the listener''s word-averaged evoked field at the sample at 100 ms; fT/cm (primary panel)'], ng), ...
    'mag', 'grand-average magnetometer field at 100 ms; fT; symmetric limits +-max|value|', ...
    'eeg', [eeg_sentence ' Symmetric limits at max |value|.'], ...
    'grad_variant_rms_of_grand_average', 'pair RMS of the grand-average field (mean over listeners of the word-averaged evoked field) at 100 ms; variant file only; the primary panel shows the mean of the per-listener pair RMS', ...
    'interpolation', 'FieldTrip ft_plot_topo (interplim mask, griddata natural-neighbour) over the sensors plus MNE-style pseudo-points beyond the outline (value = mean of neighbouring sensors); colour only inside the head outline', ...
    'head_positions', head_sentence, ...
    'rendering', ['MATLAB/FieldTrip computes; each map is a lossless PNG raster (one pixel per interpolation grid cell, about 670 dpi, exact ' ...
        'colour-table lookup) placed unsampled in the PDF by mv4_compose.py (matplotlib; Flate, no JPEG); head outline, sensor dots, ' ...
        'text and colour-bar frame and ticks are vector; the colour bars are lossless images of the same lookup table (>= 630 dpi)']);
J.provenance = mv4_prov(fullfile(P.code, 'fig1d_proto.m'), {inp, fullfile(P.work, 'export_inputs.json')}, t0);
fid = fopen(fullfile(P.out, 'fig1d_proto.json'), 'w'); fwrite(fid, unicode2native(jsonencode(J, 'PrettyPrint', true), 'UTF-8')); fclose(fid);
disp(jsonencode(R, 'PrettyPrint', true));
end
