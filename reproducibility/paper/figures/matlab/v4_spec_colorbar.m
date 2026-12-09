function spec = v4_spec_colorbar(spec, rect, cmap, clim, ticks, ticklabels, label, orient, extend, swatch, name)
% V4_SPEC_COLORBAR  Colour-bar item with explicit tick labels, optional extend triangles ('none'|'min'|'max'|
% 'both'; drawn in the end colours of the lookup table, length = bar height) and an optional below-range swatch
% (horizontal bars only): swatch = struct('color', rgb, 'label', str, 'w_mm', w, 'gap_mm', g) or [].
S = mv4_style();
it.type = 'colorbar';
it.name = name;
it.rect = rect;
it.lut = cmap;
it.clim = clim;
it.ticks = ticks;
it.ticklabels = ticklabels;
it.label = label;
it.orient = orient;
it.fs_tick = S.fs_tick;
it.fs_label = S.fs_label;
it.lw = S.lw;
it.tick_mm = 0.8;
it.color = S.ink;
it.extend = extend;
if ~isempty(swatch), it.below_swatch = swatch; end
assert(numel(ticks) == numel(ticklabels), 'ticks and labels differ in number');
assert(all(ticks >= clim(1) - 1e-12 & ticks <= clim(2) + 1e-12), 'tick outside the colour limits');
spec.items{end + 1} = it;
end
