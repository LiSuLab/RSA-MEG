function [out, spec] = mv4_topo_plot(spec, ax_mm, L, vals, o, name)
% MV4_TOPO_PLOT  Topographic map with FieldTrip interpolation, confined to the head outline, written into a
% figure spec (MV4_SPEC_NEW) for mv4_compose.py.
%   spec  : figure spec;  ax_mm : [x y d d] mm from the top-left (square map box)
%   L     : layout from MV4_TOPO_LAYOUT;  vals : one value per layout channel (same order as L.label)
%   o     : struct with fields cmap, clim, highlight (logical, optional), diam_mm (grid resolution),
%           marker_size (pt), hl_size (pt), hl_style ('open'|'filled'), interp (default 'natural')
%   name  : raster name (work/rasters/<stem>__<name>.png)
% Interpolation: FieldTrip ft_plot_topo, interplim 'mask' (grid covers the outline disc; values outside the disc
% are NaN = not drawn), interpmethod 'natural' (MATLAB griddata natural-neighbour interpolation: every grid
% value is a convex combination of neighbouring point values, so colours never exceed the data range) over the
% sensors plus the pseudo-points of MV4_TOPO_EXTRA (MNE-style 'head' extrapolation, border = mean of the
% neighbouring sensors). Tested alternatives (test_interp.m, 2026-12-08): FieldTrip's default 'v4' biharmonic
% spline overshoots (EEG 100 ms: grid minimum -0.66 uV vs data minimum -0.56 uV with pseudo-points; far more
% without), 'cubic' overshoots slightly and shows triangle facets; 'natural' stays inside the data range.
% Output: the interpolated grid is colour-mapped with the exact lookup of MV4_VAL2RGB (each grid cell = one
% pixel; cells outside the outline disc are white) and written as a lossless PNG raster of about 670 dpi
% (grid of max(201, ceil(diam_mm / 25.4 * 600)) cells across the disc diameter of diam_mm / 1.12 mm); the
% head outline (circle, nose, ears), sensor dots and highlight rings are vector items drawn on top.
% Layout units -> mm: X_mm = x + (X + 1.12 R) * d / (2.24 R), Y_mm = y + (1.18 R - Y) * d / (2.24 R).
S = mv4_style();
if ~isfield(o, 'highlight') || isempty(o.highlight), o.highlight = false(numel(vals), 1); end
if ~isfield(o, 'marker_size'), o.marker_size = 1.1; end
if ~isfield(o, 'hl_size'), o.hl_size = 2.4; end
if ~isfield(o, 'hl_style'), o.hl_style = 'open'; end
if ~isfield(o, 'interp'), o.interp = 'natural'; end
if ~isfield(o, 'hl_lw'), o.hl_lw = 0.45; end      % highlight ring width, pt (v4 panels: 0.5)
G = max(201, ceil(o.diam_mm / 25.4 * 600));
vals = double(vals(:));
[xe, ye, ve, einfo] = mv4_topo_extra(L.pos2(:, 1), L.pos2(:, 2), vals, L.R);
tf = figure('Visible', 'off');
tax = axes(tf);
[Zft, h] = ft_plot_topo([L.pos2(:, 1); xe], [L.pos2(:, 2); ye], [vals; ve], 'mask', L.mask, 'interplim', 'mask', ...
    'interpmethod', o.interp, 'gridscale', G, 'style', 'surf', 'shading', 'flat', 'clim', o.clim, 'parent', tax);
Zi = double(h.CData);
assert(isequaln(Zi, double(Zft)), 'surface CData differs from the returned grid');
dx = h.XData(1, 2) - h.XData(1, 1);
dy = h.YData(2, 1) - h.YData(1, 1);
xi = h.XData(1, :) + dx / 2;      % ft_plot_topo shifts the surface by half a cell for flat shading
yi = h.YData(:, 1)' + dy / 2;
close(tf);
assert(all(diff(xi) > 0) && all(diff(yi) > 0), 'grid axes not ascending');
R = L.R;
x0 = ax_mm(1); y0 = ax_mm(2); d = ax_mm(3);
sc = d / (2.24 * R);
tomm = @(X, Y) [x0 + (X + 1.12 * R) * sc, y0 + (1.18 * R - Y) * sc];
rgb = mv4_val2rgb(Zi, o.cmap, o.clim);
rgb(isnan(rgb)) = 1;              % outside the outline: white (page background)
rgb = flipud(rgb);                % row 1 = top (largest y)
rect = [x0 + (xi(1) - dx / 2 + 1.12 * R) * sc, y0 + (1.18 * R - (yi(end) + dy / 2)) * sc, ...
    (xi(end) - xi(1) + dx) * sc, (yi(end) - yi(1) + dy) * sc];
[spec, imit] = mv4_spec_image(spec, rgb, rect, name);
for k = 1:numel(L.outline)
    spec = mv4_spec_lines(spec, {tomm(L.outline{k}(:, 1), L.outline{k}(:, 2))}, S.ink, S.lw);
end
xy = tomm(L.pos2(:, 1), L.pos2(:, 2));
hl = logical(o.highlight(:));
spec = mv4_spec_markers(spec, xy(~hl, :), o.marker_size, S.ink, 'none', 0);
if any(hl)
    if strcmp(o.hl_style, 'open')
        spec = mv4_spec_markers(spec, xy(hl, :), o.hl_size, 'none', S.ink, o.hl_lw);
        spec = mv4_spec_markers(spec, xy(hl, :), o.marker_size, S.ink, 'none', 0);
    else
        spec = mv4_spec_markers(spec, xy(hl, :), o.hl_size, S.ink, [1 1 1], 0.3);
    end
end
out.xi = xi; out.yi = yi; out.Zi = Zi; out.gridscale = G;
out.extra_x = xe; out.extra_y = ye; out.extra_v = ve; out.extra_info = einfo;
inside = hypot(repmat(xi, numel(yi), 1), repmat(yi', 1, numel(xi))) < L.R * 0.999;
out.n_grid_nan_inside_outline = sum(isnan(Zi(inside)));
out.grid_range = [min(Zi(:), [], 'omitnan') max(Zi(:), [], 'omitnan')];
out.data_range = [min(vals) max(vals)];
out.interp = o.interp;
out.values = vals; out.pos2 = L.pos2; out.label = L.label; out.clim = o.clim;
out.highlight = o.highlight;
out.axes_mm = ax_mm;
out.mm_per_layout_unit = sc;
out.sensor_xy_mm = xy;
out.raster = imit;
end
