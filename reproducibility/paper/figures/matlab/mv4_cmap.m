function C = mv4_cmap(stops, n)
% MV4_CMAP  n-entry colormap from evenly spaced hex colour stops, linear RGB interpolation.
% Same construction as matplotlib LinearSegmentedColormap.from_list(name, stops) with N = n
% (lookup table sampled at linspace(0, 1, n)), so colours match the v3 Python figures.
k = numel(stops);
rgb = zeros(k, 3);
for i = 1:k
    h = strrep(stops{i}, '#', '');
    rgb(i, :) = [hex2dec(h(1:2)) hex2dec(h(3:4)) hex2dec(h(5:6))] / 255;
end
x = linspace(0, 1, k);
xi = linspace(0, 1, n);
C = [interp1(x, rgb(:,1), xi)' interp1(x, rgb(:,2), xi)' interp1(x, rgb(:,3), xi)'];
end
