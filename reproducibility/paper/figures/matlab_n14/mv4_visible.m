function [vis, zmin] = mv4_visible(u, v, d, F, pu, pv, pd, tol)
% MV4_VISIBLE  Visibility of query points (pu, pv, pd) in an orthographic view of the triangle mesh with
% vertex screen coordinates (u, v) and depths d (smaller = nearer; MV4_VIEW_UVD). For each query point the
% depth of the nearest surface along its view ray is found exactly: every triangle whose screen projection
% contains the point (triangles found through a 2-mm grid hash of their screen bounding boxes) is
% intersected (planar barycentric interpolation of the vertex depths) and the minimum is taken. A point is
% visible if no triangle covers it or pd <= zmin + tol (mm).
b = 2;
u0 = min(u); v0 = min(v);
tu = u(F); tv = v(F);
i0 = floor((min(tu, [], 2) - u0) / b); i1 = floor((max(tu, [], 2) - u0) / b);
j0 = floor((min(tv, [], 2) - v0) / b); j1 = floor((max(tv, [], 2) - v0) / b);
nI = max(i1) + 1; nJ = max(j1) + 1;
bins = []; tris = [];
for di = 0:max(i1 - i0)
    for dj = 0:max(j1 - j0)
        sel = find((i1 - i0) >= di & (j1 - j0) >= dj);
        bins = [bins; (i0(sel) + di) + nI * (j0(sel) + dj)]; %#ok<AGROW>
        tris = [tris; sel]; %#ok<AGROW>
    end
end
[bins, ord] = sort(bins); tris = tris(ord);
cnt = accumarray(bins + 1, 1, [nI * nJ 1]);
stop = cumsum(cnt); start = stop - cnt + 1;
n = numel(pu);
vis = true(n, 1); zmin = inf(n, 1);
for k = 1:n
    bi = floor((pu(k) - u0) / b); bj = floor((pv(k) - v0) / b);
    if bi < 0 || bj < 0 || bi >= nI || bj >= nJ, continue; end
    q = bi + nI * bj + 1;
    if cnt(q) == 0, continue; end
    t = tris(start(q):stop(q));
    A = [tu(t, 1) tv(t, 1)]; B = [tu(t, 2) tv(t, 2)]; C = [tu(t, 3) tv(t, 3)];
    den = (B(:, 2) - C(:, 2)) .* (A(:, 1) - C(:, 1)) + (C(:, 1) - B(:, 1)) .* (A(:, 2) - C(:, 2));
    w1 = ((B(:, 2) - C(:, 2)) .* (pu(k) - C(:, 1)) + (C(:, 1) - B(:, 1)) .* (pv(k) - C(:, 2))) ./ den;
    w2 = ((C(:, 2) - A(:, 2)) .* (pu(k) - C(:, 1)) + (A(:, 1) - C(:, 1)) .* (pv(k) - C(:, 2))) ./ den;
    w3 = 1 - w1 - w2;
    in = abs(den) > 1e-12 & w1 >= -1e-9 & w2 >= -1e-9 & w3 >= -1e-9;
    if ~any(in), continue; end
    dt = d(F(t(in), :));
    if size(dt, 2) ~= 3, dt = reshape(dt, [], 3); end
    z = w1(in) .* dt(:, 1) + w2(in) .* dt(:, 2) + w3(in) .* dt(:, 3);
    zmin(k) = min(z);
    vis(k) = pd(k) <= zmin(k) + tol;
end
end
