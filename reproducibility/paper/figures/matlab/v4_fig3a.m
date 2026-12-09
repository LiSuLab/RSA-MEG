function v4_fig3a()
% V4_FIG3A  Package $F/maps/Fig3a (MAP_SPEC_V4 r4 section 2.4 with S1 m8, S0 D2/D3/D4/K6/K11/K12): Exp B physics on
% the inflated left hemisphere (fsaverage, 163,842 vertices), mean over the Exp B heads.
%   Tile 1 (42 x 29 mm): EEG/MEG sensitivity ratio in dB (generation forward: perturbed skull, each head's EEG gain
%     rescaled to the default total power), DIV +-10 dB with extend triangles (display constant), patch-union
%     outlines labelled HG / STG / IFG. Patch-union outlines everywhere (tiles 1-4 and the key) are a two-tone stroke:
%     white #ffffff 1.0-pt under-stroke, ink #191919 0.5-pt solid stroke on top (lead ruling on stage-1 deviation f,
%     2026-12-09; replaces K11's #666666 for this outline only).
%   Tiles 2-4 (28 x 19 mm): grey anatomy, patch-union outline, half-maximum region (>= 0.5 x max) of the noise-free
%     head-mean point spread (inversion forward) per inverse: MEG solid, EEG dashed, JOINT dash-dot, 0.7 pt; B9
%     display clean-up and smoothing for display. Line key in the panel.
% Input: work/v4/fig3a_inputs.mat (export_inputs_v4.py) and sim/q2mod/results/expB_physics.json (legend numbers).
t0 = mv4_utc();
P = mv4_setup();
P4 = v4_paths();
S = mv4_style();
C = v4_cfg();
TT = struct('col', S.ink, 'lw', C.lw_patch, 'under_col', [1 1 1], 'under_lw', 1.0);   % two-tone patch outline (lead ruling)
inp = fullfile(P4.w4, 'fig3a_inputs.mat');
D = load(inp);
physf = fullfile(P.V, 'sim', 'q2mod', 'results', 'expB_physics.json');
PH = jsondecode(fileread(physf));
G = mv4_fsavg();
sites = {'HG', 'STG', 'IFG'};
ops = {'MEG', 'EEG', 'JOINT'};
opname = struct('MEG', 'MEG', 'EEG', 'EEG', 'JOINT', 'JOINT');   % label "JOINT" in every figure (lead ruling, CHK-FIG stage 1A F8)
opcol = struct('MEG', C.col_meg, 'EEG', C.col_eeg, 'JOINT', C.col_joint);
opdash = struct('MEG', [], 'EEG', C.dash, 'JOINT', C.dashdot);
NS = 2562;
ratio = double(D.ratio_db(:));
assert(numel(ratio) == 2 * NS && all(isfinite(ratio(1:NS))) && all(isnan(ratio(NS + 1:end))));
assert(all(double(D.ratio_n_heads(1:NS)) == double(D.n_heads_expB)));
lim = C.fig3a_clim_db;
n_beyond = sum(abs(ratio(1:NS)) > lim);
patch = struct(); hm = struct(); b9 = struct();
for s = sites
    ix = double(D.(['patch_' s{1}]));
    v = zeros(2 * NS, 1); v(ix) = 1;
    assert(all(ix <= NS));
    patch.(s{1}) = v;
    for o = ops
        h = logical(D.(sprintf('hm_%s_%s', o{1}, s{1})));
        assert(~any(h(NS + 1:end)));
        [td, tinfo] = mv4_truth_display(h(1:NS), G.lh.ico_tris);
        hm.(s{1}).(o{1}) = [double(td(:)); zeros(NS, 1)];
        hm.(s{1}).([o{1} '_raw']) = h;
        b9.(s{1}).(o{1}) = tinfo;
    end
end
% ---------------- layout
W = 88; H = 58;
spec = v4_pkg_new('Fig3a', W, H);
late = {};
r1 = [1.0, 5.0, 42.0, 29.0];
o1 = struct('cmap', S.cmap_div, 'clim', [-lim lim], 'show_rule', @(x) isfinite(x));
outl = struct('ico', {patch.HG, patch.STG, patch.IFG}, 'level', 0.5, 'color', TT.col, 'lw', TT.lw, 'dash', [], ...
    'smooth', C.smooth_iter, 'tag', sites);
n0 = numel(late);
[spec, late, tr1] = v4_tile(spec, late, G, 'lh', ratio, o1, r1, 'ratio_db', outl);
assert(numel(late) - n0 == 3 && isequal({tr1.outlines.tag}, sites), 'a patch outline is missing from tile 1');
% labels next to the patch outlines (HG and IFG above, STG below)
side = struct('HG', 'above', 'STG', 'below', 'IFG', 'above');
lab_pos = struct();
for k = 1:3
    Pp = cell2mat(late{n0 + k}.polylines(:));
    s = sites{k};
    xc = (min(Pp(:, 1)) + max(Pp(:, 1))) / 2;
    if strcmp(side.(s), 'above')
        spec = mv4_spec_text(spec, xc, min(Pp(:, 2)) - 0.5, s, 'size', S.fs_tick, 'va', 'bottom');
        lab_pos.(s) = [xc, min(Pp(:, 2)) - 0.5];
    else
        spec = mv4_spec_text(spec, xc, max(Pp(:, 2)) + 0.5, s, 'size', S.fs_tick, 'va', 'top');
        lab_pos.(s) = [xc, max(Pp(:, 2)) + 0.5];
    end
end
late = two_tone(late, n0, tr1, sites, TT);
assert(numel(late) - n0 == 6, 'two-tone patch outlines in tile 1');
tk = [-lim 0 lim];
cbr = [46.0, 8.0, 1.5, 22.0];
spec = v4_spec_colorbar(spec, cbr, S.cmap_div, [-lim lim], tk, v4_fmt_ticks(tk), '', 'v', 'both', [], 'ratio_db');
% colour-bar label as its own text item, rotated as the colour-bar label of MV4_COMPOSE (reads upwards, centred on the
% bar), its left edge at 53.75 mm: 1.5 mm right of the widest tick label ("-10", right edge 52.24 mm by the compose
% font metrics) instead of the compose default 0.5 mm (CHK-FIG part B: the label touched "-10")
spec = mv4_spec_text(spec, 53.75, cbr(2) + cbr(4) / 2, 'EEG/MEG sensitivity (dB)', 'size', S.fs_label, ...
    'rotation', 90, 'ha', 'center', 'va', 'top');
% line key (outline styles of tiles 2-4)
kx = 62.0; ky = 9.0; kdy = 3.6; kl = 6.0;
keys = {'MEG', 'EEG', 'JOINT', 'patch'};
for k = 1:numel(keys)
    y = ky + (k - 1) * kdy;
    if strcmp(keys{k}, 'patch')
        col = TT.col; lw = TT.lw; ds = []; lab = 'simulated patch';
        spec = mv4_spec_lines(spec, {[kx y; kx + kl y]}, TT.under_col, TT.under_lw, []);   % under-stroke
    else
        col = opcol.(keys{k}); lw = C.lw_psf; ds = opdash.(keys{k}); lab = opname.(keys{k});
    end
    spec = mv4_spec_lines(spec, {[kx y; kx + kl y]}, col, lw, ds);
    spec = mv4_spec_text(spec, kx + kl + 1.0, y, lab, 'size', S.fs_tick, 'ha', 'left', 'va', 'center');
end
% tiles 2-4
tw = 28.0; th = 19.0; ty = 38.5; txs = [1.0, 30.5, 60.0];
grey = struct('cmap', S.cmap_seq, 'clim', [0 1], 'show_rule', @(x) false(size(x)));
tr = cell(1, 3);
for k = 1:3
    s = sites{k};
    rect = [txs(k), ty, tw, th];
    spec = mv4_spec_text(spec, rect(1) + tw / 2, ty - 0.7, s, 'size', S.fs_label, 'weight', 'bold', 'va', 'bottom');
    ol = struct('ico', {patch.(s), hm.(s).MEG, hm.(s).EEG, hm.(s).JOINT}, 'level', 0.5, ...
        'color', {TT.col, opcol.MEG, opcol.EEG, opcol.JOINT}, 'lw', {TT.lw, C.lw_psf, C.lw_psf, C.lw_psf}, ...
        'dash', {[], opdash.MEG, opdash.EEG, opdash.JOINT}, 'smooth', C.smooth_iter, 'tag', {'patch', 'MEG', 'EEG', 'JOINT'});
    nk = numel(late);
    [spec, late, tr{k}] = v4_tile(spec, late, G, 'lh', zeros(2 * NS, 1), grey, rect, ['psf_' s], ol);
    late = two_tone(late, nk, tr{k}, {'patch'}, TT);
    assert(numel(tr{k}.outlines) == 4, 'an outline is missing in tile %s', s);
    tr{k}.site = s;
end
spec.items = [spec.items late];
% ---------------- checks: set visibility and outline-to-set distance (full-resolution mesh)
g = G.lh;
[u, v, dep] = mv4_view_uvd(g.inflated, 'lh', 'lateral');
Nv = mv4_vertex_normals(g.inflated, g.faces);
chk = struct();
for s = sites
    for o = [ops {'patch'}]
        if strcmp(o{1}, 'patch'), f0 = patch.(s{1})(1:NS); else, f0 = hm.(s{1}).(o{1})(1:NS); end
        ind = (g.W * f0) >= 0.5;
        vis = mv4_visible(u, v, dep, g.faces, u(ind), v(ind), dep(ind), 0.5);
        fs = g.W * f0;
        for it = 1:C.smooth_iter, fs = 0.5 * fs + 0.5 * (g.Asm * fs); end
        Lr = mv4_isoline(g.inflated, g.faces, g.W * f0, 0.5, Nv, 0);
        Ld = mv4_isoline(g.inflated, g.faces, fs, 0.5, Nv, 0);
        A = cell2mat(Lr(:)); B = cell2mat(Ld(:));
        dmin = inf(size(B, 1), 1);
        for j0 = 1:2000:size(A, 1)
            Aj = A(j0:min(j0 + 1999, size(A, 1)), :);
            dmin = min(dmin, sqrt(min((B(:, 1) - Aj(:, 1)').^2 + (B(:, 2) - Aj(:, 2)').^2 + (B(:, 3) - Aj(:, 3)').^2, [], 2)));
        end
        chk.(s{1}).(o{1}) = struct('n_hi_vertices', sum(ind), 'visible_frac_lateral', mean(vis), ...
            'outline_to_set_boundary_mm', struct('median', median(dmin), 'p95', q95(dmin), 'max', max(dmin)), ...
            'rule', 'displayed (smoothed for display) iso-line vs the iso-line of the set indicator before smoothing, inflated surface');
    end
end
% ---------------- values.json
V = struct();
V.panel_id = 'Fig3a'; V.family = 'A';
V.quantity = ['Tile 1: EEG/MEG whitened single-dipole sensitivity ratio (dB, positive = EEG higher), mean over the ' ...
    'Exp B heads; tiles 2-4: half-maximum regions of the head-mean point spread of a simulated patch per inverse'];
V.definition = ['gen_sens_ratio_EEGpertGM_MEG_db from expB_maps.npz: generation forward (the Exp A generator''s ' ...
    'perturbed skull, each head''s EEG gain rescaled to the default total power). Half-maximum region = vertices with ' ...
    'psfmean_<op>_<site>_15 >= 0.5 x its maximum (inversion forward, noise-free, mean over the heads). Patch = union of ' ...
    'the simulated 15-mm patches over the heads (q2_group.npz patchfs_<site>_15).'];
V.forward = struct('tile1', 'generation forward', 'tiles2to4', 'inversion forward (psfmean_*; S0 D3)');
V.scale = struct('lut', 'DIV (v3 figlib DIV_STOPS, 256 entries)', 'clim_db', [-lim lim], 'ticks', tk, 'extend', 'both', ...
    'display_constant', 'cfg fig3a_clim_db (S0 D2)', 'map_min_max_db', [min(ratio(1:NS)) max(ratio(1:NS))]);
V.beyond_limits = struct('n', n_beyond, 'of', NS, 'frac', n_beyond / NS, 'shown_as', sprintf('%d of %s (%.1f %%)', ...
    n_beyond, mv4_fmt_int(NS), 100 * n_beyond / NS), 'key', 'NEEDS_KEY', 'rule', sprintf('|ratio| > %g dB, lh ico4 vertices', lim));
V.view = 'left hemisphere, lateral, fsaverage inflated surface (163,842 vertices), orthographic';
V.size_mm = [W H];
V.n_heads = struct('value', double(D.n_heads_expB), 'key', 'expB.n_heads', 'note', 'legend and values.json only');
V.patch_mean_note = ['The patch ratio in the legend is the dB of the linear mean over the patch vertices and heads, ' ...
    'a quantity distinct from the mean of the dB map.'];
nums = {};
for s = sites
    g_ = PH.group_sites.(s{1});
    nums{end + 1} = numrec(sprintf('%s depth below the inner skull (mm)', s{1}), g_.patch_mean_depth_inner_skull_mm.mean_over_heads, ...
        'legend', sprintf('expB.site.%s.depth_inner_skull_mm.mean', s{1}), physf, ...
        sprintf('group_sites.%s.patch_mean_depth_inner_skull_mm.mean_over_heads', s{1})); %#ok<AGROW>
    nums{end + 1} = numrec(sprintf('%s patch EEG/MEG sensitivity ratio, generation forward (dB)', s{1}), ...
        g_.patch_gen_sens_ratio_EEGpertGM_MEG_db.mean_over_heads, 'legend', ...
        sprintf('expB.site.%s.gen_sens_ratio_EEGpertGM_MEG_db.mean', s{1}), physf, ...
        sprintf('group_sites.%s.patch_gen_sens_ratio_EEGpertGM_MEG_db.mean_over_heads', s{1})); %#ok<AGROW>
    for o = ops
        q = g_.psf_prediction_inversion_forward.(o{1});
        nums{end + 1} = numrec(sprintf('%s %s half-maximum spread SD (mm), inversion forward', s{1}, opname.(o{1})), q.sd_halfmax_mm, ...
            'legend', sprintf('expB.site.%s.psf.%s.sd_halfmax_mm', s{1}, o{1}), physf, ...
            sprintf('group_sites.%s.psf_prediction_inversion_forward.%s.sd_halfmax_mm', s{1}, o{1})); %#ok<AGROW>
        n_hm = sum(hm.(s{1}).([o{1} '_raw']));
        assert(n_hm == q.n_halfmax_vertices, 'half-max count differs from expB_physics.json');
        nums{end + 1} = numrec(sprintf('%s %s half-maximum vertices', s{1}, opname.(o{1})), n_hm, 'values.json', ...
            sprintf('expB.site.%s.psf.%s.n_halfmax_vertices', s{1}, o{1}), physf, ...
            sprintf('group_sites.%s.psf_prediction_inversion_forward.%s.n_halfmax_vertices', s{1}, o{1})); %#ok<AGROW>
    end
    nums{end + 1} = numrec(sprintf('%s patch-union vertices', s{1}), sum(patch.(s{1})), 'values.json', 'NEEDS_KEY', ...
        inp, sprintf('patch_%s', s{1})); %#ok<AGROW>
end
nums{end + 1} = numrec('vertices beyond +-10 dB', n_beyond, V.beyond_limits.shown_as, 'NEEDS_KEY', inp, 'ratio_db');
nums{end + 1} = numrec('heads', double(D.n_heads_expB), 'legend', 'expB.n_heads', physf, 'heads');
V.numbers = nums;
V.cfg_constants = {struct('name', 'fig3a_clim_db', 'value', lim, 'use', 'colour limits with extend triangles (S0 D2)'), ...
    struct('name', 'hm_frac', 'value', C.hm_frac, 'use', 'half-maximum rule'), ...
    struct('name', 'b9_max_piece', 'value', C.b9_max_piece, 'use', 'display rule for the half-maximum sets (B9)'), ...
    struct('name', 'smooth_iter', 'value', C.smooth_iter, 'use', 'outlines smoothed for display'), ...
    struct('name', 'lw_patch', 'value', TT.lw, 'use', 'patch-union outline (pt), ink #191919 on top of the under-stroke'), ...
    struct('name', 'lw_patch_under', 'value', TT.under_lw, 'use', 'patch-union outline white #ffffff under-stroke (pt), lead ruling 2026-12-09'), ...
    struct('name', 'lw_psf', 'value', C.lw_psf, 'use', 'half-maximum outlines (pt)')};
V.styles = struct('MEG', struct('color', '#6e2397', 'line', 'solid'), 'EEG', struct('color', '#b54d98', 'line', 'dashed'), ...
    'JOINT', struct('color', '#191919', 'line', 'dash-dot'), 'patch', struct('color', '#191919', 'line', 'solid 0.5 pt', 'under_stroke', '#ffffff 1.0 pt'));
V.display_notes = {'Outlines are smoothed for display; the half-maximum regions use the B9 display rule (single-vertex holes filled, pieces of three or fewer vertices omitted).'};
assert(C.b9_max_piece == 3);
V.b9_display_rule = b9;
V.label_positions_mm = lab_pos;
V.tiles = [{tr1}, tr];
V.checks = chk;
V.text_on_panel = [sites, {'EEG/MEG sensitivity (dB)'}, v4_fmt_ticks(tk), {'MEG', 'EEG', 'JOINT', 'simulated patch'}, sites];
readme = {'# Fig3a: Exp B physics, left hemisphere (map package, EXEC-FIG)', '', ...
    ['- **Tile 1.** ' V.definition], ...
    sprintf('- **Scale.** DIV +-%g dB with extend triangles (display constant); %s vertices beyond (NEEDS_KEY).', lim, V.beyond_limits.shown_as), ...
    '- **Patch-union outline (tiles 1-4, key).** Two-tone stroke: white #ffffff 1.0 pt under ink #191919 0.5 pt, solid.', ...
    '- **Tiles 2-4.** Half-maximum outlines MEG #6e2397 solid, EEG #b54d98 dashed, JOINT #191919 dash-dot, 0.7 pt; inversion forward; smoothed for display.', ...
    '- **Legend numbers.** Depths, patch ratios (generation forward) and half-maximum SDs (inversion forward) carry `expB.site.*` keys; head count `expB.n_heads`.', ...
    ['- **Note.** ' V.patch_mean_note], ...
    '- **Data.** `sim/q2mod/results/expB_maps.npz`, `expB_physics.json`, `sim/q2mod/cache/q2_group.npz` via `figures/matlab_v4/work/v4/fig3a_inputs.mat`.'};
prov = mv4_prov(fullfile(P.code, 'v4_fig3a.m'), [{inp, physf}, G.files], t0);
out = v4_pkg_write(spec, V, readme, prov);
disp(out);
end

function late = two_tone(late, n0, tr, tags, TT)
% TWO_TONE  For the outlines of one tile appended to late after index n0 (one item per outline with >= 1 run, in the
% order of tr.outlines), every outline whose tag is in tags gets a white under-stroke item inserted before it.
ol = tr.outlines;
j = n0; idx = [];
for k = 1:numel(ol)
    if ol(k).n_runs >= 1
        j = j + 1;
        if any(strcmp(ol(k).tag, tags)), idx(end + 1) = j; end %#ok<AGROW>
    end
end
assert(j == numel(late), 'outline items and records differ');
assert(numel(idx) == numel(tags), 'a patch outline has no visible run');
out = late(1:n0);
for q = n0 + 1:numel(late)
    if any(q == idx)
        it = late{q};
        assert(isequal(it.color, TT.col) && it.lw == TT.lw && isempty(it.dash));
        u = it; u.color = TT.under_col; u.lw = TT.under_lw;
        out{end + 1} = u; %#ok<AGROW>
    end
    out{end + 1} = late{q}; %#ok<AGROW>
end
late = out;
end

function r = numrec(name, value, shown_as, key, values_file, field)
r = struct('name', name, 'value', value, 'shown_as', shown_as, 'key', key, 'values_file', values_file, 'field', field);
end

function q = q95(x)
x = sort(x(:));
q = x(max(1, ceil(0.95 * numel(x))));
end

function s = mv4_fmt_int(n)
s = regexprep(sprintf('%d', n), '(\d)(?=(\d{3})+$)', '$1,');
end
