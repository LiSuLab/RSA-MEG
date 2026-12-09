function [spec, late, trs] = v4_pair(spec, late, G, vals, o, x, y, bw, bh, gap, name, outl)
% V4_PAIR  lh / rh lateral tiles of one ico4 map side by side (V4_TILE twice): lh at [x y bw bh], rh at
% [x + bw + gap, y, bw, bh]. Returns the two tile records.
if nargin < 12, outl = struct('ico', {}, 'level', {}, 'color', {}, 'lw', {}, 'dash', {}, 'smooth', {}, 'tag', {}); end
trs = cell(1, 2);
hs = {'lh', 'rh'};
for k = 1:2
    rect = [x + (k - 1) * (bw + gap), y, bw, bh];
    [spec, late, trs{k}] = v4_tile(spec, late, G, hs{k}, vals, o, rect, sprintf('%s_%s', name, hs{k}), outl);
end
end
