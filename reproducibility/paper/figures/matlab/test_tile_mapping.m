function test_tile_mapping()
% TEST_TILE_MAPPING  Unit test of the cortex-tile pixel mapping: render small coloured squares (0.6 mm) at
% known screen positions with the same figure / axes / view(2) / print settings as MV4_CORTEX_TILE and check
% that their pixel centroids equal the predicted positions col = (u - XLim1) / diff(XLim) * ncols (0-based
% pixel edges) within 0.5 px; also checks the depth order (a nearer square hides a farther one).
P = mv4_setup();
sz = [17.5 12.2]; dpi = 640;
xl = [-120 120]; yl = xl(1) / (sz(1) / sz(2)) * [1 -1]; yl = sort(yl);
pts = [-100 -60; 0 0; 75 30; 110 -40; -30 45];
cols = lines(size(pts, 1));
fig = mv4_figure(sz(1), sz(2));
ax = axes(fig, 'Units', 'normalized', 'Position', [0 0 1 1]);
h = 7;     % half-size in data units
for k = 1:size(pts, 1)
    patch(ax, 'Vertices', [pts(k, 1) + [-h h h -h]' pts(k, 2) + [-h -h h h]' zeros(4, 1)], 'Faces', [1 2 3; 1 3 4], ...
        'FaceVertexCData', repmat(cols(k, :), 4, 1), 'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'none');
end
% depth test: red square at z = +5 (nearer) over a green one at z = -5, overlapping at (40, -20)
patch(ax, 'Vertices', [30 -30 -5; 50 -30 -5; 50 -10 -5; 30 -10 -5], 'Faces', [1 2 3; 1 3 4], 'FaceVertexCData', repmat([0 1 0], 4, 1), ...
    'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'none');
patch(ax, 'Vertices', [35 -25 5; 45 -25 5; 45 -15 5; 35 -15 5], 'Faces', [1 2 3; 1 3 4], 'FaceVertexCData', repmat([1 0 0], 4, 1), ...
    'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'none');
set(ax, 'XLim', xl, 'YLim', yl, 'ZLim', [-10 10], 'Visible', 'off', 'Clipping', 'off');
view(ax, 2);
drawnow;
f = fullfile(P.work, 'test_tile_mapping.png');
print(fig, f, '-dpng', sprintf('-r%d', dpi));
close(fig);
img = double(imread(f)) / 255;
[H, W, ~] = size(img);
res = struct('png_px', [W H], 'dpi', [W / (sz(1) / 25.4), H / (sz(2) / 25.4)]);
err = zeros(size(pts, 1), 2);
for k = 1:size(pts, 1)
    m = all(abs(img - reshape(cols(k, :), 1, 1, 3)) < 0.02, 3);
    [r, c] = find(m);
    obs = [mean(c) - 0.5, mean(r) - 0.5];                   % pixel centre of the 1-based index -> 0-based edge coords
    pred = [(pts(k, 1) - xl(1)) / diff(xl) * W, (yl(2) - pts(k, 2)) / diff(yl) * H];
    err(k, :) = obs - pred;
    res.n_px(k) = numel(r);
end
res.centroid_err_px = err;
res.max_abs_err_px = max(abs(err(:)));
pc = [(40 - xl(1)) / diff(xl) * W, (yl(2) + 20) / diff(yl) * H];
c0 = squeeze(img(round(pc(2) + 0.5), round(pc(1) + 0.5), :))';
res.depth_test_centre_rgb = c0;
res.depth_test_pass = all(abs(c0 - [1 0 0]) < 0.02);
res.pass = res.max_abs_err_px <= 0.5 && res.depth_test_pass && all(res.dpi >= 600);
fid = fopen(fullfile(P.work, 'test_tile_mapping.json'), 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true)); fclose(fid);
disp(jsonencode(res, 'PrettyPrint', true));
assert(res.pass, 'tile mapping test failed');
end
