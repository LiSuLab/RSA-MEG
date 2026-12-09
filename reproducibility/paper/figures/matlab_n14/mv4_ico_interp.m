function [W, info] = mv4_ico_interp(sph, tris, nico)
% MV4_ICO_INTERP  Sparse linear-interpolation matrix from the ico4 vertices (the first nico vertices of the
% fsaverage mesh; the v3 maps are defined there) to every vertex of the full-resolution fsaverage mesh.
% For each full-resolution vertex, the ico4 triangle (source-space use_tris) that contains it on the sphere
% (?h.sphere, the surface on which the ico4 source space was defined) is found, and the weights are the
% barycentric coordinates of the ray through the vertex in that planar triangle. Vertices 1..nico get weight
% exactly 1 on themselves, so the rendered values there equal the stored values bit for bit.
U = sph ./ vecnorm(sph, 2, 2);
N = size(U, 1);
Uc = U(1:nico, :);
nt = size(tris, 1);
inc = zeros(nico, 7); cnt = zeros(nico, 1);
for t = 1:nt
    for j = 1:3
        v = tris(t, j); cnt(v) = cnt(v) + 1; inc(v, cnt(v)) = t;
    end
end
assert(max(cnt) <= 7);
near = zeros(N, 1);
for s = 1:20000:N
    e = min(N, s + 19999);
    [~, near(s:e)] = max(U(s:e, :) * Uc', [], 2);
end
T = zeros(N, 1); B = zeros(N, 3);
todo = true(N, 1); todo(1:nico) = false;
for slot = 1:size(inc, 2)
    t = zeros(N, 1); t(todo) = inc(near(todo), slot);
    q = find(todo & t > 0);
    if isempty(q), continue; end
    [w, ok] = bary(U(q, :), tris(t(q), :), Uc);
    q = q(ok);
    T(q) = t(q); B(q, :) = w(ok, :); todo(q) = false;
end
info.n_fallback = sum(todo);
for i = find(todo)'                          % fallback: search every triangle
    [w, ok] = bary(repmat(U(i, :), nt, 1), tris, Uc);
    k = find(ok, 1);
    assert(~isempty(k), 'vertex %d not inside any ico triangle', i);
    T(i) = k; B(i, :) = w(k, :);
end
B(B < 0) = 0;                                % round-off at edges (|w| < 1e-9) -> clamp and renormalise
B = B ./ sum(B, 2);
rows = repmat((nico + 1:N)', 1, 3);
cols = tris(T(nico + 1:N), :);
vals = B(nico + 1:N, :);
W = sparse([(1:nico)'; rows(:)], [(1:nico)'; cols(:)], [ones(nico, 1); vals(:)], N, nico);
info.row_sum_maxdev = full(max(abs(sum(W, 2) - 1)));
info.min_weight = full(min(nonzeros(W)));
info.n_vertices = N;
info.T = T; info.B = B;
end

function [w, ok] = bary(p, T, Uc)
A = Uc(T(:, 1), :); Bv = Uc(T(:, 2), :); C = Uc(T(:, 3), :);
BC = cross(Bv, C, 2);
d = dot(A, BC, 2);
w = [dot(p, BC, 2) ./ d, dot(A, cross(p, C, 2), 2) ./ d, dot(A, cross(Bv, p, 2), 2) ./ d];
s = sum(w, 2);
w = w ./ s;
ok = all(w >= -1e-9, 2) & s > 0;
end
