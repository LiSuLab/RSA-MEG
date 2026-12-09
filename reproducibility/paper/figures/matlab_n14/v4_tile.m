function [spec, late, tr] = v4_tile(spec, late, G, hemi, vals, o, rect, name, outl)
% V4_TILE  One lateral cortex tile of a v4 package: MV4_CORTEX_TILE on the inflated fsaverage surface (163,842
% vertices) for the ico4 map vals (5124 values, lh then rh), the raster as a lossless image item (V4_SPEC_IMAGE)
% and the outlines as vector line items appended to 'late' (drawn after every raster).
%   o    : cmap, clim, show_rule (on interpolated values), optional mask (5124 logical; drawn where the interpolated
%          indicator >= 0.5)
%   outl : struct array with fields ico (5124 values), level, color, lw, dash, smooth, tag; an outline is drawn only
%          if some vertex of this hemisphere reaches the level
off = G.(hemi).offset;
ix = off + (1:2562);
oo = struct('surf', 'inflated', 'cmap', o.cmap, 'clim', o.clim, 'show_rule', o.show_rule, 'size_mm', rect(3:4));
if isfield(o, 'mask') && ~isempty(o.mask), oo.mask_ico = logical(o.mask(ix)); end
ol = struct('ico', {}, 'level', {}, 'color', {}, 'lw', {}, 'dash', {}, 'smooth', {});
tags = {};
for k = 1:numel(outl)
    f = double(outl(k).ico(ix));
    if any(f(:) >= outl(k).level)
        ol(end + 1) = struct('ico', f(:), 'level', outl(k).level, 'color', outl(k).color, 'lw', outl(k).lw, ...
            'dash', outl(k).dash, 'smooth', outl(k).smooth); %#ok<AGROW>
        tags{end + 1} = outl(k).tag; %#ok<AGROW>
    end
end
oo.outlines = ol;
[rgb, info] = mv4_cortex_tile(G, hemi, 'lateral', vals(ix), oo);
[spec, it] = v4_spec_image(spec, rgb, rect, name);
cnt = struct('tag', {}, 'level', {}, 'n_points', {}, 'n_visible', {}, 'n_runs', {}, 'visible_frac', {});
for k = 1:numel(info.outlines)
    q = info.outlines(k);
    L = cellfun(@(p) [rect(1) + p(:, 1) * rect(3), rect(2) + p(:, 2) * rect(4)], q.xy_frac, 'UniformOutput', false);
    tmp = mv4_spec_lines(struct('items', {{}}), L, q.color, q.lw, q.dash);
    late = [late tmp.items]; %#ok<AGROW>
    cnt(end + 1) = struct('tag', tags{k}, 'level', q.level, 'n_points', q.n_points, 'n_visible', q.n_visible, ...
        'n_runs', numel(q.xy_frac), 'visible_frac', q.n_visible / max(1, q.n_points)); %#ok<AGROW>
end
tr = struct('name', name, 'hemi', hemi, 'view', 'lateral', 'surf', 'inflated', 'rect_mm', rect, 'file', it.file, ...
    'md5', it.md5, 'px', info.px, 'dpi', info.dpi, 'xlim', info.xlim, 'ylim', info.ylim, ...
    'n_ico4_coloured', sum(info.show(1:2562)), 'n_hi_coloured', sum(info.show), 'outlines', cnt, 'clim', o.clim);
end
