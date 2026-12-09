function spec = mv4_spec_colorbar(spec, rect, cmap, clim, ticks, label, orient)
% MV4_SPEC_COLORBAR  Colour bar item: rect [x y w h] mm; cmap n x 3 (the exact lookup table of the map);
% clim; ticks (labels formatted with MV4_FMT, typographic minus); label; orient 'h' (ticks, tick labels and
% label below) or 'v' (on the right). mv4_compose.py draws the bar as a lossless image (each pixel = the
% lookup-table entry of the value at its centre, >= 630 dpi along both axes), a 0.5-pt frame, outward 0.8-mm
% ticks on one side and the labels as text.
if nargin < 7, orient = 'h'; end
S = mv4_style();
it.type = 'colorbar';
it.rect = rect;
it.lut = cmap;
it.clim = clim;
it.ticks = ticks;
it.ticklabels = arrayfun(@mv4_fmt, ticks, 'UniformOutput', false);
it.label = label;
it.orient = orient;
it.fs_tick = S.fs_tick;
it.fs_label = S.fs_label;
it.lw = S.lw;
it.tick_mm = 0.8;
it.color = S.ink;
spec.items{end + 1} = it;
end
