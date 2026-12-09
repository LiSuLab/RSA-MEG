function rgb = mv4_val2rgb(v, cmap, clim)
% MV4_VAL2RGB  Map values to colours exactly as matplotlib's Normalize + lookup table:
%   x = (v - clim(1)) / (clim(2) - clim(1)); index = floor(x * n), x == 1 -> n - 1, clipped to [0, n-1]
%   (values beyond the limits take the end colours). NaN -> NaN rows.
% v: any shape; returns [numel(v) x 3] for vectors, or [size(v) 3] for matrices.
n = size(cmap, 1);
sz = size(v);
x = (double(v(:)) - clim(1)) / (clim(2) - clim(1));
idx = floor(x * n);
idx(idx >= n) = n - 1;
idx(idx < 0) = 0;
out = nan(numel(x), 3);
ok = ~isnan(x);
out(ok, :) = cmap(idx(ok) + 1, :);
if isvector(v)
    rgb = out;
else
    rgb = reshape(out, [sz 3]);
end
end
