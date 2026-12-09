function [rgb, info] = mv4_cortex_tile(G, hemi, viewname, vals_ico, o)
% MV4_CORTEX_TILE  Render one hemisphere view of an ico4 map on the full-resolution fsaverage surface.
%   vals_ico : 2562 values of this hemisphere (map indices offset+1 .. offset+2562)
%   o.surf      : 'inflated' (default) or 'pial'
%   o.cmap, o.clim : colour map and limits (exact lookup, MV4_VAL2RGB)
%   o.show_rule : function handle on the full-resolution values -> logical (vertices drawn in colour)
%   o.mask_ico  : optional 2562 logical (v4): vertices are coloured only where the interpolated indicator >= 0.5
%   o.outlines  : struct array with fields ico (2562 values), level, color, lw (pt), dash ([] or [on off] pt),
%                 smooth (iterations of lazy 1-ring averaging of the interpolated field before contouring)
%   o.size_mm   : [w h] of the tile;  o.dpi : raster resolution (default 640, so >= 600 after any rounding)
%   o.ka_data, o.kd_data : shading of data colours (default 1 and 0: data colours are the exact lookup-table
%                 colours, unshaded); o.ka_grey, o.kd_grey : shading of the grey anatomy (default 0.45, 0.60)
% Rendering: pre-computed per-vertex shading, colour = base * min(1, ka + kd * |n . w|) (n = area-weighted vertex
% normal, w = direction to the camera; a head-light without specular term), no MATLAB lighting
% (FaceLighting 'none'), so every rendered colour is known exactly. Anatomy = binary sulcal greys (sulc > 0 =
% sulcus, as v3) for uncoloured vertices only. Orthographic view drawn in 2-D (view(2)) with vertices
% [u v -depth] (MV4_VIEW_UVD), so XLim/YLim map exactly onto the raster edges (test_tile_mapping.m).
% Values between ico4 vertices are linear (barycentric) interpolations (MV4_ICO_INTERP); at the ico4 vertices
% they equal the stored values. Outlines are NOT rasterised: each iso-line is computed on the full-resolution
% mesh (MV4_ISOLINE, lifted 0.35 mm along the normal), projected, split into visible runs with an exact
% depth test against the mesh (MV4_VISIBLE, tolerance 0.5 mm) and returned in tile coordinates
% (fractions of the tile width / height from its top-left corner) for drawing as vector lines.
P = mv4_paths();
S = mv4_style();
if ~isfield(o, 'surf'), o.surf = 'inflated'; end
if ~isfield(o, 'outlines'), o.outlines = []; end
if ~isfield(o, 'dpi'), o.dpi = 640; end
if ~isfield(o, 'ka_data'), o.ka_data = 1.0; end
if ~isfield(o, 'kd_data'), o.kd_data = 0.0; end
if ~isfield(o, 'ka_grey'), o.ka_grey = 0.45; end
if ~isfield(o, 'kd_grey'), o.kd_grey = 0.60; end
g = G.(hemi);
V = g.(o.surf);
F = g.faces;
nv = size(V, 1);
vals_hi = g.W * double(vals_ico(:));
show = o.show_rule(vals_hi);
if isfield(o, 'mask_ico') && ~isempty(o.mask_ico)   % v4: mask defined on the ico4 vertices, drawn where the
    show = show & (g.W * double(o.mask_ico(:)) >= 0.5);   % interpolated indicator >= 0.5 (MAP_SPEC_V4 1.2)
end
[u, v, dep, w] = mv4_view_uvd(V, hemi, viewname);
Nv = mv4_vertex_normals(V, F);
cosv = abs(Nv * w(:));
s_data = min(1, o.ka_data + o.kd_data * cosv);
s_grey = min(1, o.ka_grey + o.kd_grey * cosv);
base = repmat(S.gyrus, nv, 1);
base(g.sulc > 0, :) = repmat(S.sulcus, sum(g.sulc > 0), 1);
C = base .* s_grey;
C0 = base;
C0(show, :) = mv4_val2rgb(vals_hi(show), o.cmap, o.clim);
C(show, :) = C0(show, :) .* s_data(show);
% screen window with the tile's aspect ratio, 2 mm padding around the surface
pad = 2;
ub = [min(u) max(u)]; vb = [min(v) max(v)];
uw = diff(ub) + 2 * pad; vh = diff(vb) + 2 * pad;
asp = o.size_mm(1) / o.size_mm(2);
if uw / vh > asp, vh = uw / asp; else, uw = vh * asp; end
xl = mean(ub) + [-uw uw] / 2;
yl = mean(vb) + [-vh vh] / 2;
fig = mv4_figure(o.size_mm(1), o.size_mm(2));
ax = axes(fig, 'Units', 'normalized', 'Position', [0 0 1 1]);
p = patch(ax, 'Vertices', [u v -dep], 'Faces', F, 'FaceVertexCData', C, 'FaceColor', 'interp', ...
    'EdgeColor', 'none', 'FaceLighting', 'none');
set(ax, 'XLim', xl, 'YLim', yl, 'ZLim', [min(-dep) - 1, max(-dep) + 1], 'Visible', 'off', 'Clipping', 'off');
view(ax, 2);
drawnow;
tdir = fullfile(P.work, 'tiles'); if ~exist(tdir, 'dir'), mkdir(tdir); end
tmp = fullfile(tdir, sprintf('tile_%s_%s_%d.png', hemi, viewname, feature('getpid')));
print(fig, tmp, '-dpng', sprintf('-r%d', o.dpi));
rgb = imread(tmp);
delete(tmp);
info.rendered_rgb_vertex = p.FaceVertexCData;      % read back from the rendered object (after shading)
close(fig);
% vector outlines
ol_out = struct('xy_frac', {}, 'color', {}, 'lw', {}, 'dash', {}, 'n_points', {}, 'n_visible', {}, 'level', {});
for k = 1:numel(o.outlines)
    ol = o.outlines(k);
    f = g.W * double(ol.ico(:));
    for it = 1:ol.smooth
        f = 0.5 * f + 0.5 * (g.Asm * f);
    end
    Ls = mv4_isoline(V, F, f, ol.level, Nv, 0.35);
    runs = {}; npt = 0; nvis = 0;
    for j = 1:numel(Ls)
        [pu, pv, pd] = mv4_view_uvd(Ls{j}, hemi, viewname);
        vis = mv4_visible(u, v, dep, F, pu, pv, pd, 0.5);
        npt = npt + numel(vis); nvis = nvis + sum(vis);
        fx = (pu - xl(1)) / diff(xl);
        fy = (yl(2) - pv) / diff(yl);
        r = runs_of(vis);
        for q = 1:size(r, 1)
            runs{end + 1} = [fx(r(q, 1):r(q, 2)) fy(r(q, 1):r(q, 2))]; %#ok<AGROW>
        end
    end
    ol_out(end + 1) = struct('xy_frac', {runs}, 'color', ol.color, 'lw', ol.lw, 'dash', ol.dash, ...
        'n_points', npt, 'n_visible', nvis, 'level', ol.level); %#ok<AGROW>
end
info.outlines = ol_out;
info.values_hi = vals_hi;
info.show = show;
info.rgb_vertex_unshaded = C0;
info.shade = struct('ka_data', o.ka_data, 'kd_data', o.kd_data, 'ka_grey', o.ka_grey, 'kd_grey', o.kd_grey, ...
    's_data_range_shown', [min(s_data(show)) max(s_data(show))], 's_grey_range', [min(s_grey) max(s_grey)]);
info.vals_ico_in = double(vals_ico(:));
info.surf = o.surf; info.hemi = hemi; info.view = viewname;
info.xlim = xl; info.ylim = yl;
info.px = [size(rgb, 2) size(rgb, 1)];
info.dpi = [size(rgb, 2) / (o.size_mm(1) / 25.4), size(rgb, 1) / (o.size_mm(2) / 25.4)];
end

function r = runs_of(vis)
% start / end indices of runs of >= 2 consecutive visible points
vis = vis(:)';
dv = diff([false vis false]);
s = find(dv == 1); e = find(dv == -1) - 1;
keep = (e - s) >= 1;
r = [s(keep)' e(keep)'];
end
