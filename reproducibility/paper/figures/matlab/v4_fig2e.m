function v4_fig2e(mods)
% V4_FIG2E  Packages $F/maps/Fig2e (MEG) and $F/maps/FigS8 (EEG) (MAP_SPEC_V4 r4 sections 2.2, 2.3; A12): example
% group maps on the inflated left hemisphere, 4 cells (HG-15 / STG-15 x uniform / pure pattern, middle energy, MNE) x
% 4 methods (U1, M1, M2, M2d), the realisation whose M2 geodesic peak error equals the cell median (v3 rule).
% Quantity: group map / its null-calibrated threshold. Colour where the interpolated ratio >= 0.5 (display threshold;
% sequential, 0.5 .. vmax common to MEG and EEG), grey below 0.5, two-tone dashed line at ratio = 1 (ink #191919
% 0.5 pt dashed over a white 1.0-pt under-stroke; CHK-FIG stage 1A F1, lead ruling 2026-12-09), solid black line = the
% point-spread region (simulated patch joined with the half-maximum region of the modality's mean point-spread
% function; display rule B9 and smoothing for display; scoring used the full region). Built on fig2e_proto.m
% (passed CHK-FIG round 2). Input: work/fig2e_inputs.mat (export_inputs.py).
if nargin < 1, mods = {'meg', 'eeg'}; end
t0 = mv4_utc();
P = mv4_setup();
S = mv4_style();
RL = struct('col', S.ink, 'lw', 0.5, 'under_col', [1 1 1], 'under_lw', 1.0);   % ratio = 1 line (F1)
C = v4_cfg();
inp = fullfile(P.work, 'fig2e_inputs.mat');
M = load(inp);
G = mv4_fsavg();
cells = cellstr(M.cells); cells = cells(:)'; meths = cellstr(M.methods); meths = meths(:)';
assert(isequal(meths, {'U1', 'M1', 'M2', 'M2d'}), 'unexpected method order');
codes = containers.Map({'uniform', 'pure_pattern'}, {'uniform', 'pure pattern'});
pmax = struct();
for m_ = {'meg', 'eeg'}
    r_ = M.([m_{1} '_selected']) ./ M.([m_{1} '_thr']);
    pmax.(m_{1}) = max(r_(:));
end
vmax = max(pmax.meg, pmax.eeg);
clim_ = [C.disp_thr_ratio vmax];
tk = [C.disp_thr_ratio 1 2];
assert(vmax > 2, 'tick 2 outside the scale');
pid = struct('meg', 'Fig2e', 'eeg', 'FigS8');
blk = struct('meg', 'MEG', 'eeg', 'EEG');
nkey = struct('meg', 'q1v4.design.n_heads.meg', 'eeg', 'q1v4.design.n_heads.eeg');
x0 = 0.5; lab = 17.0; tw = 17.6; th = 12.0; hdr = 5.0;
W = 88; H = 64;
assert(x0 + lab + 4 * tw <= W);
for im = 1:numel(mods)
    mod = mods{im};
    sel = M.([mod '_selected']); thr = M.([mod '_thr']); truth = logical(M.([mod '_truth']));
    invf = fullfile(P.V, 'sim', 'results', 'B0_inventory.json');
    INV = jsondecode(fileread(invf));
    nheads = double(INV.virtual_groups.(['N_' mod]));
    assert(nheads == numel(INV.virtual_groups.(mod)), 'head count differs from the head list');
    ple = M.([mod '_ple_M2_geo_mm']);
    mjf = fullfile(P.V, 'sim', 'results', sprintf('fig2d_maps_%s.json', mod));
    MJ = jsondecode(fileread(mjf));
    rsel = cellfun(@(c) MJ.cells.(matlab.lang.makeValidName(c)).selected_r, cells);
    pj = cellfun(@(c) MJ.cells.(matlab.lang.makeValidName(c)).selected_M2_ple_geo_mm, cells);
    assert(all(abs(pj(:) - ple(:)) < 1e-9), ...
        'selected peak errors differ between the json and the inputs');
    ratio = sel ./ thr;
    tdisp = false(size(truth));
    b9 = struct();
    for i = 1:numel(cells)
        key = matlab.lang.makeValidName(cells{i});
        for h = {'lh', 'rh'}
            off = G.(h{1}).offset;
            [td, tinfo] = mv4_truth_display(truth(i, off + (1:2562)), G.(h{1}).ico_tris);
            tdisp(i, off + (1:2562)) = td;
            b9.(key).(h{1}) = tinfo;
        end
    end
    spec = v4_pkg_new(pid.(mod), W, H);
    late = {};
    spec = mv4_spec_text(spec, 5.0, 3.7, blk.(mod), 'size', 7.0, 'weight', 'bold', 'ha', 'left', 'va', 'baseline');
    for j = 1:4
        spec = mv4_spec_text(spec, x0 + lab + (j - 0.5) * tw, hdr - 1.3, meths{j}, 'weight', 'bold', 'size', S.fs_label, 'va', 'baseline');
    end
    tiles = {};
    plabels = cell(1, 4);
    rowlab = cell(1, 4);
    for i = 1:4
        parts = strsplit(cells{i}, '|');
        rowlab{i} = sprintf('%s %s', strrep(parts{1}, '_', '-'), codes(parts{2}));
        y = hdr + (i - 1) * th;
        spec = mv4_spec_text(spec, x0 + lab - 0.8, y + th / 2 - 0.3, sprintf('%s\n%s', strrep(parts{1}, '_', '-'), codes(parts{2})), ...
            'ha', 'right', 'va', 'bottom', 'size', S.fs_tick);
        if ple(i) >= M.ple_sentinel_mm, pe = 'contralateral'; else, pe = sprintf('%.0f mm', ple(i)); end
        plabels{i} = pe;
        spec = mv4_spec_text(spec, x0 + lab - 0.8, y + th / 2 + 0.4, sprintf('M2 peak error\n%s', pe), ...
            'ha', 'right', 'va', 'top', 'size', S.fs_tick, 'color', S.ink2);
        for j = 1:4
            r = squeeze(ratio(i, j, :));
            rect = [x0 + lab + (j - 1) * tw, y, tw, th];
            o = struct('cmap', S.cmap_seq, 'clim', clim_, 'show_rule', @(v) v >= C.disp_thr_ratio);
            outl = struct('ico', {double(tdisp(i, :)'), r}, 'level', {0.5, C.ratio_line}, 'color', {S.ink, RL.col}, ...
                'lw', {C.lw_outline, RL.lw}, 'dash', {[], C.dash}, 'smooth', {C.smooth_iter, 0}, 'tag', {'point-spread region', 'ratio = 1'});
            name = sprintf('%s_%s', matlab.lang.makeValidName(cells{i}), meths{j});
            nk = numel(late);
            [spec, late, tr] = v4_tile(spec, late, G, 'lh', r, o, rect, name, outl);
            late = under_stroke(late, nk, tr, 'ratio = 1', RL);
            tr.cell = cells{i}; tr.method = meths{j}; tr.realisation = sprintf('r%d', rsel(i));
            tr.n_ico4_ratio_ge_disp_lh = sum(r(1:2562) >= C.disp_thr_ratio);
            tr.n_ico4_ratio_ge1_lh = sum(r(1:2562) >= 1);
            tr.n_ico4_ratio_ge1_all = sum(r >= 1);
            tr.source = struct('values', sprintf('work/fig2e_inputs.mat:%s_selected(%d,%d,:) ./ %s_thr(%d,%d)', mod, i, j, mod, i, j), ...
                'truth', sprintf('%s_truth(%d,:)', mod, i));
            tiles{end + 1} = tr; %#ok<AGROW>
        end
    end
    spec.items = [spec.items late];
    sw = struct('color', S.gyrus, 'label', ['< ' mv4_fmt(C.disp_thr_ratio)], 'w_mm', 2.4, 'gap_mm', 1.2);
    spec = v4_spec_colorbar(spec, [x0 + lab + 6, hdr + 4 * th + 1.5, 4 * tw - 10, 1.4], S.cmap_seq, clim_, tk, v4_fmt_ticks(tk), ...
        'group map / threshold', 'h', 'none', sw, 'ratio');
    % ---------------- values.json
    V = struct();
    V.panel_id = pid.(mod); V.family = 'A';
    V.quantity = sprintf('%s group map divided by its null-calibrated threshold (example realisations)', blk.(mod));
    V.definition = ['Group map = mean over the simulated heads of the single-head map of each method (U1 cross-validated ANOVA map, ' ...
        'M1 correlation RSA, M2 crossnobis with full normalisation, M2d crossnobis with diagonal normalisation), divided by the ' ...
        'map''s null-calibrated threshold (0.95 quantile of the null maximum statistic, MNE inverse). Shown for the realisation ' ...
        'whose M2 geodesic peak error equals the cell median (lower median for an even count; ties to the lowest realisation).'];
    V.N = struct('heads_key', nkey.(mod), 'heads', nheads, 'note', 'head count stated in the legend only (key token)');
    V.scale = struct('lut', 'SEQ_BLUE (v3 figlib, 256 entries)', 'clim', clim_, 'ticks', tk, 'extend', 'none', ...
        'below_swatch', sprintf('grey, ratio < %g', C.disp_thr_ratio), 'shared_with', 'Fig2e and FigS8 (identical colour-bar item)', ...
        'vmax_rule', 'larger of the MEG and EEG panel maxima', 'panel_max', pmax);
    V.mask = sprintf('colour where the interpolated ratio >= %g; grey below', C.disp_thr_ratio);
    V.view = 'left hemisphere, lateral, fsaverage inflated surface (163,842 vertices), orthographic';
    V.size_mm = [W H];
    V.realisations = arrayfun(@(r) sprintf('r%d', r), rsel(:)', 'UniformOutput', false);
    V.realisation_source = sprintf('%s: cells.<cell>.selected_r', mjf);
    V.cells = cells; V.methods = meths;
    V.text_on_panel = [{blk.(mod)}, meths, rowlab, ...
        cellfun(@(s) ['M2 peak error ' s], plabels, 'UniformOutput', false), {'group map / threshold', sw.label}];
    nums = {};
    nums{end + 1} = numrec('colour-scale maximum (vmax)', vmax, 'colour-bar end', 'NEEDS_KEY', 'checkers_local/CHK-FIG/chk_fig2e.json', ...
        'meg_matlab_vmax / eeg_matlab_vmax (max over both)');
    for i = 1:4
        nums{end + 1} = numrec(sprintf('M2 peak error, %s', cells{i}), ple(i), plabels{i}, 'NEEDS_KEY', 'checkers_local/CHK-FIG/chk_fig2e.json', ...
            sprintf('%s_matlab_ple_labels[%d]', mod, i - 1)); %#ok<AGROW>
    end
    nums{end + 1} = numrec('heads', nheads, 'legend token', nkey.(mod), 'sim/results/B0_inventory.json', ...
        sprintf('virtual_groups.N_%s', mod));
    V.numbers = nums;
    V.cfg_constants = {struct('name', 'disp_thr_ratio', 'value', C.disp_thr_ratio, 'use', 'display threshold and colour-scale start'), ...
        struct('name', 'ratio_line', 'value', C.ratio_line, 'use', 'dashed iso-line (significance threshold): ink 0.5 pt over a white 1.0-pt under-stroke'), ...
        struct('name', 'ratio_line_lw', 'value', [RL.lw RL.under_lw], 'use', 'ratio = 1 line widths (pt): ink dashed, white under-stroke'), ...
        struct('name', 'ticks', 'value', tk, 'use', 'colour-bar ticks'), ...
        struct('name', 'b9_max_piece', 'value', C.b9_max_piece, 'use', 'display rule: point-spread pieces of up to this many vertices omitted'), ...
        struct('name', 'smooth_iter', 'value', C.smooth_iter, 'use', 'outline smoothed for display (lazy 1-ring averaging iterations)'), ...
        struct('name', 'patch_radius_mm', 'value', 15, 'use', 'cell names HG-15, STG-15 (simulated patch radius)')};
    assert(C.b9_max_piece == 3, 'display note wording assumes pieces of three or fewer vertices');
    V.display_notes = { ...
        sprintf(['Colour shows the group map divided by its null-calibrated threshold where this ratio is at least %g, a display ' ...
            'threshold; grey marks ratios below %g.'], C.disp_thr_ratio, C.disp_thr_ratio), ...
        'The dashed line marks a ratio of 1, the significance threshold.', ...
        ['The solid black line outlines the point-spread region: the simulated patch joined with the half-maximum region of the ' ...
            'modality''s mean point-spread function.'], ...
        ['For display, single-vertex holes in the point-spread region are filled, pieces of three or fewer vertices are omitted ' ...
            'and the outline is smoothed for display; scoring used the full region.']};
    V.b9_display_rule = b9;
    V.tiles = tiles;
    V.counts_ge1_all = reshape(cellfun(@(t) t.n_ico4_ratio_ge1_all, tiles), 4, 4)';
    readme = {sprintf('# %s: example group maps, %s (map package, EXEC-FIG)', pid.(mod), blk.(mod)), '', ...
        ['- **Quantity.** ' V.quantity '.'], ['- **Definition.** ' V.definition], ...
        sprintf('- **Scale.** SEQ_BLUE %g..%.4f (vmax NEEDS_KEY), shared with %s; grey below %g; dashed line at 1 (ink 0.5 pt over white 1.0 pt).', ...
            C.disp_thr_ratio, vmax, ternary(strcmp(mod, 'meg'), 'FigS8', 'Fig2e'), C.disp_thr_ratio), ...
        ['- **Outline.** ' V.display_notes{3} ' ' V.display_notes{4}], ...
        sprintf('- **Heads.** `%s` (legend token).', nkey.(mod)), ...
        sprintf('- **Data.** `sim/results/fig2d_maps_%s.{json,npz}`, `thresholds_%s.json`, `sim/code/sim_config.json` via `figures/matlab_v4/work/fig2e_inputs.mat`.', mod, mod), ...
        '- **Drawing.** MATLAB R2025b + FieldTrip 20251218 render the inflated fsaverage surface (163,842 vertices) at 640 dpi; `mv4_compose.py draw_spec` places the rasters and vector outlines.'};
    prov = mv4_prov(fullfile(P.code, 'v4_fig2e.m'), [{inp, mjf, invf}, G.files], t0);
    o = v4_pkg_write(spec, V, readme, prov);
    disp(o);
end
end

function late = under_stroke(late, n0, tr, tag, RL)
% UNDER_STROKE  Insert a solid white under-stroke for the outline with this tag of one tile (items after n0, one per
% outline with >= 1 run, in the order of tr.outlines), placed before the tile's first outline item, so the solid black
% point-spread line also lies on top of the white casing.
ol = tr.outlines;
j = n0; q = [];
for k = 1:numel(ol)
    if ol(k).n_runs >= 1
        j = j + 1;
        if strcmp(ol(k).tag, tag), q = j; end
    end
end
assert(j == numel(late), 'outline items and records differ');
if isempty(q), return; end
it = late{q};
assert(isequal(it.color, RL.col) && it.lw == RL.lw && ~isempty(it.dash));
u = it; u.color = RL.under_col; u.lw = RL.under_lw; u.dash = [];
late = [late(1:n0), {u}, late(n0 + 1:end)];
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);
end

function y = ternary(c, a, b)
if c, y = a; else, y = b; end
end
