function [disp_t, info] = mv4_truth_display(t, tris)
% MV4_TRUTH_DISPLAY  Display-only clean-up of a truth region on one ico4 hemisphere (2562 vertices,
% triangles = source-space use_tris): (1) single-vertex holes are filled (non-truth vertices forming a
% connected component of size 1 of the non-truth set other than its largest component); (2) truth pieces
% (connected components of the truth set) of <= 3 vertices are omitted; larger pieces are kept. Scoring in
% the simulation used the full stored truth region; this is only for drawing the outline.
t = logical(t(:));
n = numel(t);
A = sparse(tris(:, [1 2 3 2 3 1]), tris(:, [2 3 1 1 2 3]), 1, n, n);
A = double(A > 0);
info.n_truth = sum(t);
sz0 = pieces(A, t);
info.piece_sizes_before = sort(sz0, 'descend')';
% holes
idx = find(~t);
if ~isempty(idx) && any(t)
    cb = conncomp(graph(A(idx, idx)));
    sz = accumarray(cb(:), 1);
    [~, bg] = max(sz);
    holes = setdiff(1:numel(sz), bg);
    info.hole_sizes = sort(sz(holes), 'descend')';
    single = ismember(cb(:), holes(sz(holes) == 1));
    t(idx(single)) = true;
    info.n_single_vertex_holes_filled = sum(single);
else
    info.hole_sizes = [];
    info.n_single_vertex_holes_filled = 0;
end
% small pieces
[sz, lab] = pieces(A, t);
small = find(sz <= 3);
drop = ismember(lab, small);
info.n_pieces_omitted = numel(small);
info.omitted_piece_sizes = sort(sz(small), 'descend')';
info.n_vertices_omitted = sum(drop);
t(drop) = false;
info.piece_sizes_kept = sort(sz(sz > 3), 'descend')';
info.n_truth_displayed = sum(t);
disp_t = t;
end

function [sz, lab] = pieces(A, t)
lab = zeros(numel(t), 1);
idx = find(t);
if isempty(idx), sz = zeros(0, 1); return; end
c = conncomp(graph(A(idx, idx)));
lab(idx) = c(:);
sz = accumarray(c(:), 1);
end
