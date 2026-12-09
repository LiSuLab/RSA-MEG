function fig2e_proto(mods)
% FIG2E_PROTO  Fig 2e prototype (plan v4 1.2 e, 4.3): the v3 Fig 2 group maps re-rendered on the cortex.
% Content identical to v3 Fig 2d: for HG-15 and STG-15, uniform and pure-pattern codes (middle source energy
% E2, MNE), the selected realisation (the one whose M2 geodesic peak error equals the cell median), each
% method's group map divided by its own null-calibrated threshold (U1, M1, M2, M2d); colour = ratio for
% ratio > 0 (sequential, 0 .. common vmax = the larger of the MEG and EEG panel maxima), grey at ratio <= 0;
% black line = point-spread region (that modality's mean point-spread function >= half its maximum, joined with the
% simulated patch; drawn after a display-only clean-up, MV4_TRUTH_DISPLAY), white dashed line = ratio = 1.
% Outputs per modality: spec work/spec/fig2e_proto_<mod>.json -> out/fig2e_proto_<mod>.{pdf,png} (via
% mv4_compose.py) and out/fig2e_proto_<mod>.json; for MEG also a both-hemisphere lateral/medial demonstration
% (HG-15 pure pattern, whose median M2 peak lies in the right hemisphere) and a pial variant.
if nargin < 1, mods = {'meg', 'eeg'}; end
t0 = mv4_utc();
P = mv4_setup();
S = mv4_style();
inp = fullfile(P.work, 'fig2e_inputs.mat');
M = load(inp);
G = mv4_fsavg();
cells = cellstr(M.cells); meths = cellstr(M.methods);
codes = containers.Map({'uniform', 'pure_pattern'}, {'uniform', 'pure pattern'});
% ---------- common colour scale (lead decision MINOR-7): vmax = larger of the MEG and EEG panel maxima ----------
pmax = struct();
for m_ = {'meg', 'eeg'}
    r_ = M.([m_{1} '_selected']) ./ M.([m_{1} '_thr']);
    pmax.(m_{1}) = max(r_(:));
end
vmax = max(pmax.meg, pmax.eeg);
tk = [0 1 mv4_floor_sig(vmax)];
cblabel = 'group map / threshold (median-error realisation)';
% ---------- block geometry: one modality block <= 88 mm wide, two side by side <= 180 mm ----------
x0 = 0.5; lab = 16.5; tw = 17.5; th = 12.0; hdr = 4.5; cbh = 1.4;
Wb = x0 + lab + 4 * tw + 0.5; Hb = hdr + 4 * th + 10;
for im = 1:numel(mods)
    mod = mods{im};
    sel = M.([mod '_selected']); thr = M.([mod '_thr']); truth = logical(M.([mod '_truth']));
    ple = M.([mod '_ple_M2_geo_mm']);
    ratio = sel ./ thr;                                  % cells x methods x 5124
    J = struct(); J.tiles = {};
    rec = struct('cell', {}, 'method', {}, 'hemi', {}, 'view', {}, 'surf', {}, 'values_hi', {}, 'show', {}, ...
        'rgb_vertex', {}, 'vals_ico_in', {}, 'figure', {}, 'axes_mm', {}, 'xlim', {}, 'ylim', {}, ...
        'px', {}, 'dpi', {}, 'outline_counts', {}, 'shade', {});
    J.figure_mm = struct();
    specs = {};
    % display truth per cell and hemisphere
    tdisp = false(size(truth));
    J.truth_display = struct();
    for i = 1:numel(cells)
        key = matlab.lang.makeValidName(cells{i});
        for h = {'lh', 'rh'}
            off = G.(h{1}).offset;
            [td, tinfo] = mv4_truth_display(truth(i, off + (1:2562)), G.(h{1}).ico_tris);
            tdisp(i, off + (1:2562)) = td;
            J.truth_display.(key).(h{1}) = tinfo;
        end
    end
    % ---------- main panel: 4 cells x 4 methods, left lateral ----------
    stem = ['fig2e_proto_' mod];
    spec = mv4_spec_new(stem, Wb, Hb); J.figure_mm.(stem) = [Wb Hb];
    late = {};
    for j = 1:4
        spec = mv4_spec_text(spec, x0 + lab + (j - 0.5) * tw, hdr - 1.3, meths{j}, 'weight', 'bold', 'size', S.fs_label, 'va', 'baseline');
    end
    for i = 1:4
        parts = strsplit(cells{i}, '|');
        y = hdr + (i - 1) * th;
        spec = mv4_spec_text(spec, x0 + lab - 0.8, y + th / 2 - 0.3, sprintf('%s\n%s', strrep(parts{1}, '_', '-'), codes(parts{2})), ...
            'ha', 'right', 'va', 'bottom', 'size', S.fs_tick);
        if ple(i) >= M.ple_sentinel_mm, pe = 'contralateral'; else, pe = sprintf('%.0f mm', ple(i)); end
        spec = mv4_spec_text(spec, x0 + lab - 0.8, y + th / 2 + 0.4, sprintf('M2 peak error\n%s', pe), ...
            'ha', 'right', 'va', 'top', 'size', S.fs_small, 'color', S.ink2);
        for j = 1:4
            r = squeeze(ratio(i, j, :));
            rect = [x0 + lab + (j - 1) * tw, y, tw, th];
            [spec, late, rec, J] = add_tile(spec, late, rec, J, G, S, 'lh', 'lateral', 'inflated', r, tdisp(i, :), vmax, rect, ...
                cells{i}, meths{j}, stem);
        end
    end
    spec.items = [spec.items late];
    spec = mv4_spec_colorbar(spec, [x0 + lab + 2, hdr + 4 * th + 1.5, 4 * tw - 4, cbh], S.cmap_seq, [0 vmax], tk, cblabel, 'h');
    specs{end + 1} = mv4_spec_write(spec, struct('provenance', mv4_prov(fullfile(P.code, 'fig2e_proto.m'), [{inp}, G.files], t0))); %#ok<AGROW>
    if strcmp(mod, 'meg')
        % ---------- demonstration: both hemispheres, lateral and medial, one cell ----------
        ic = find(strcmp(cells, 'HG_15|pure_pattern|E2'));
        views = {'lh', 'lateral'; 'lh', 'medial'; 'rh', 'medial'; 'rh', 'lateral'};
        vlab = {'left lateral', 'left medial', 'right medial', 'right lateral'};
        stem2 = 'fig2e_proto_meg_both_hemispheres';
        lab2 = 9;
        W2 = x0 + lab2 + 4 * tw + 0.5; H2 = Hb;
        spec = mv4_spec_new(stem2, W2, H2); J.figure_mm.(stem2) = [W2 H2];
        late = {};
        for k = 1:4
            spec = mv4_spec_text(spec, x0 + lab2 + (k - 0.5) * tw, hdr - 1.3, vlab{k}, 'size', S.fs_tick, 'va', 'baseline');
        end
        for j = 1:4
            y = hdr + (j - 1) * th;
            spec = mv4_spec_text(spec, x0 + lab2 - 0.8, y + th / 2, meths{j}, 'weight', 'bold', 'ha', 'right', 'size', S.fs_label);
            r = squeeze(ratio(ic, j, :));
            for k = 1:4
                rect = [x0 + lab2 + (k - 1) * tw, y, tw, th];
                [spec, late, rec, J] = add_tile(spec, late, rec, J, G, S, views{k, 1}, views{k, 2}, 'inflated', r, tdisp(ic, :), vmax, rect, ...
                    cells{ic}, meths{j}, stem2);
            end
        end
        spec.items = [spec.items late];
        spec = mv4_spec_colorbar(spec, [x0 + lab2 + 2, hdr + 4 * th + 1.5, 4 * tw - 4, cbh], S.cmap_seq, [0 vmax], tk, ...
            'group map / threshold, HG-15 pure pattern (MEG)', 'h');
        specs{end + 1} = mv4_spec_write(spec, struct('provenance', mv4_prov(fullfile(P.code, 'fig2e_proto.m'), [{inp}, G.files], t0))); %#ok<AGROW>
        % ---------- pial variant: one row ----------
        ic = find(strcmp(cells, 'HG_15|uniform|E2'));
        stem3 = 'fig2e_proto_meg_pial_variant';
        thp = tw / 1.377;            % pial lateral aspect (surface extent + 2 mm padding)
        W3 = x0 + lab2 + 4 * tw + 0.5; H3 = hdr + thp + 10;
        spec = mv4_spec_new(stem3, W3, H3); J.figure_mm.(stem3) = [W3 H3];
        late = {};
        for j = 1:4
            spec = mv4_spec_text(spec, x0 + lab2 + (j - 0.5) * tw, hdr - 1.3, meths{j}, 'weight', 'bold', 'size', S.fs_label, 'va', 'baseline');
            r = squeeze(ratio(ic, j, :));
            rect = [x0 + lab2 + (j - 1) * tw, hdr, tw, thp];
            [spec, late, rec, J] = add_tile(spec, late, rec, J, G, S, 'lh', 'lateral', 'pial', r, tdisp(ic, :), vmax, rect, ...
                cells{ic}, meths{j}, stem3);
        end
        spec.items = [spec.items late];
        spec = mv4_spec_text(spec, x0 + lab2 - 0.8, hdr + thp / 2, sprintf('HG-15\nuniform\npial'), 'ha', 'right', 'size', S.fs_tick);
        spec = mv4_spec_colorbar(spec, [x0 + lab2 + 2, hdr + thp + 1.5, 4 * tw - 4, cbh], S.cmap_seq, [0 vmax], tk, ...
            'group map / threshold (MEG)', 'h');
        specs{end + 1} = mv4_spec_write(spec, struct('provenance', mv4_prov(fullfile(P.code, 'fig2e_proto.m'), [{inp}, G.files], t0))); %#ok<AGROW>
    end
    lut = S.cmap_seq; sulcus = S.sulcus; gyrus = S.gyrus; clim_ = [0 vmax]; %#ok<NASGU>
    save(fullfile(P.work, ['fig2e_rendered_' mod '.mat']), 'rec', 'lut', 'sulcus', 'gyrus', 'clim_', 'tdisp', '-v7.3');
    J.panel = sprintf('Fig 2e prototype, %s (plan v4 1.2 e / 4.3)', upper(mod));
    J.specs = specs;
    J.outputs = cellfun(@(f) strrep(strrep(f, fullfile(P.work, 'spec'), P.out), '.json', '.{pdf,png}'), specs, 'UniformOutput', false);
    J.vmax = vmax; J.colour_limits = [0 vmax]; J.ticks = tk;
    J.panel_max = pmax;
    J.colour_scale = sprintf('common to the MEG and EEG blocks: 0 .. %.4f = max(MEG panel max %.4f, EEG panel max %.4f); identical colour bars', ...
        vmax, pmax.meg, pmax.eeg);
    J.block_size_mm = struct('one_block', [Wb Hb], 'two_blocks_side_by_side', [2 * Wb Hb], ...
        'fits', sprintf('one block %.1f x %.1f mm (<= 88 mm wide); two side by side %.1f x %.1f mm (<= 180 mm)', Wb, Hb, 2 * Wb, Hb));
    J.n_tiles = numel(rec);
    J.interp_info = struct('lh', G.lh.winfo, 'rh', G.rh.winfo);
    J.rendering = ['fsaverage 163,842-vertex surface (per hemisphere; FieldTrip read_surf), ' ...
        'ico4 values linearly (barycentric, on ?h.sphere) interpolated to every vertex; one patch per tile with per-vertex colours ' ...
        'interpolated across faces, no MATLAB lighting (FaceLighting none): data colours are the exact colour-table colours, unshaded ' ...
        '(ka = 1, kd = 0, no specular); only the grey anatomy is shaded, grey x min(1, 0.45 + 0.60 |n . view|) (head-light, no specular), ' ...
        'binary sulcal greys (sulc > 0) for uncoloured vertices only, no sulcal darkening of coloured vertices; orthographic view; ' ...
        'each tile is a lossless PNG raster at 640 dpi placed unsampled in the PDF by mv4_compose.py (matplotlib; Flate, no JPEG); ' ...
        'point-spread outlines and ratio = 1 lines are vector polylines (iso-lines on the 163,842-vertex mesh, projected, hidden parts removed ' ...
        'by an exact depth test) drawn on top of the tiles; text and colour-bar frame and ticks are vector'];
    J.encoding = struct('colour', 'ratio = map / threshold for ratio > 0 (interpolated value), sequential 0..vmax (common MEG/EEG scale)', ...
        'grey', 'grey marks ratios at or below 0 (binary sulcal greys: light = gyrus, dark = sulcus, shaded)', ...
        'black_line', ['point-spread region = the simulated patch joined with the half-maximum region of that modality''s mean ' ...
            'point-spread function (one region per modality and cell, shared by every realisation); for display, single-vertex holes ' ...
            'are filled, pieces of three or fewer vertices are omitted and the outline is smoothed for display (iso-line 0.5 of the ' ...
            'interpolated display indicator after 20 iterations of lazy 1-ring averaging on the 163,842-vertex mesh); scoring used ' ...
            'the full region'], ...
        'white_dashed_line', 'iso-line at ratio = 1, the significance threshold');
    J.legend_sentences = { ...
        'Colour shows the group map divided by its null-calibrated threshold where this ratio is above 0; grey marks ratios at or below 0.', ...
        'The white dashed line marks a ratio of 1, the significance threshold.', ...
        'The black line outlines the point-spread region: the simulated patch joined with the half-maximum region of the modality''s mean point-spread function.', ...
        'For display, single-vertex holes in the point-spread region are filled, pieces of three or fewer vertices are omitted and the outline is smoothed for display; scoring used the full region.'};
    J.provenance = mv4_prov(fullfile(P.code, 'fig2e_proto.m'), [{inp}, G.files], t0);
    fid = fopen(fullfile(P.out, ['fig2e_proto_' mod '.json']), 'w'); fwrite(fid, unicode2native(jsonencode(J, 'PrettyPrint', true), 'UTF-8')); fclose(fid);
end
end

function [spec, late, rec, J] = add_tile(spec, late, rec, J, G, S, hemi, viewname, surf, r, tdisp_row, vmax, rect, cellname, meth, figname)
off = G.(hemi).offset;
rh = r(off + (1:2562));
th_ = tdisp_row(off + (1:2562));
o.surf = surf;
o.cmap = S.cmap_seq;
o.clim = [0 vmax];
o.show_rule = @(v) v > 0;
o.size_mm = rect(3:4);
ol = struct('ico', {}, 'level', {}, 'color', {}, 'lw', {}, 'dash', {}, 'smooth', {});
if any(th_)
    ol(end + 1) = struct('ico', double(th_(:)), 'level', 0.5, 'color', S.ink, 'lw', 0.5, 'dash', [], 'smooth', 20);
end
if any(rh >= 1)
    ol(end + 1) = struct('ico', rh(:), 'level', 1, 'color', [1 1 1], 'lw', 0.6, 'dash', [2.0 1.3], 'smooth', 0);
end
o.outlines = ol;
[rgb, info] = mv4_cortex_tile(G, hemi, viewname, rh, o);
name = sprintf('%s_%s_%s_%s_%s', matlab.lang.makeValidName(cellname), meth, hemi, viewname, surf);
spec = mv4_spec_image(spec, rgb, rect, name);
cnt = struct('level', {}, 'n_points', {}, 'n_visible', {}, 'n_runs', {});
for k = 1:numel(info.outlines)
    q = info.outlines(k);
    L = cellfun(@(p) [rect(1) + p(:, 1) * rect(3), rect(2) + p(:, 2) * rect(4)], q.xy_frac, 'UniformOutput', false);
    tmp = mv4_spec_lines(struct('items', {{}}), L, q.color, q.lw, q.dash);
    late = [late tmp.items]; %#ok<AGROW>
    cnt(end + 1) = struct('level', q.level, 'n_points', q.n_points, 'n_visible', q.n_visible, 'n_runs', numel(q.xy_frac)); %#ok<AGROW>
end
k = numel(rec) + 1;
rec(k).cell = cellname; rec(k).method = meth; rec(k).hemi = hemi; rec(k).view = viewname; rec(k).surf = surf;
rec(k).values_hi = info.values_hi; rec(k).show = info.show; rec(k).rgb_vertex = info.rendered_rgb_vertex;
rec(k).vals_ico_in = info.vals_ico_in;
rec(k).figure = figname; rec(k).axes_mm = rect; rec(k).xlim = info.xlim; rec(k).ylim = info.ylim;
rec(k).px = info.px; rec(k).dpi = info.dpi; rec(k).outline_counts = cnt; rec(k).shade = info.shade;
J.tiles{end + 1} = struct('figure', figname, 'cell', cellname, 'method', meth, 'hemi', hemi, 'view', viewname, 'surf', surf, ...
    'rect_mm', rect, 'raster_px', info.px, 'raster_dpi', info.dpi, 'n_suprathreshold_ico4', sum(rh >= 1), 'outlines', cnt);
end
