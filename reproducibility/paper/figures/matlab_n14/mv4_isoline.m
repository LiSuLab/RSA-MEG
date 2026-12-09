function L = mv4_isoline(V, F, f, level, Nv, offset)
% MV4_ISOLINE  Iso-contour f = level on a triangle mesh (marching triangles; linear interpolation along each
% crossing edge), chained into polylines so that dash patterns run continuously; points are moved by
% `offset` mm along the interpolated vertex normal so the line sits just above the surface.
% Returns a cell array of K x 3 polylines (closed loops repeat their first point).
s = f(:) >= level;
sf = s(F);
nin = sum(sf, 2);
X = find(nin == 1 | nin == 2);
L = {};
if isempty(X), return; end
nX = numel(X);
E = [F(X, [1 2]); F(X, [2 3]); F(X, [3 1])];
ce = s(E(:, 1)) ~= s(E(:, 2));
CE = reshape(ce, nX, 3);
assert(all(sum(CE, 2) == 2));
Ek = sort(E, 2);
[uk, ~, kid] = unique(Ek(ce, :), 'rows');
km = zeros(3 * nX, 1); km(ce) = kid;
KM = reshape(km, nX, 3);
KM = sort(KM, 2, 'descend');
seg = KM(:, 1:2);
a = uk(:, 1); b = uk(:, 2);
t = (level - f(a)) ./ (f(b) - f(a));
Pt = V(a, :) + t .* (V(b, :) - V(a, :));
Nn = Nv(a, :) + t .* (Nv(b, :) - Nv(a, :));
Nn = Nn ./ max(vecnorm(Nn, 2, 2), eps);
Pt = Pt + offset * Nn;
nn = size(uk, 1);
adj = zeros(nn, 2); deg = zeros(nn, 1);
for i = 1:size(seg, 1)
    for j = 1:2
        u = seg(i, j); deg(u) = deg(u) + 1; adj(u, min(deg(u), 2)) = i;
    end
end
used = false(size(seg, 1), 1);
starts = [find(deg == 1); (1:nn)'];
for s0 = starts'
    while true
        cand = adj(s0, adj(s0, :) > 0);
        cand = cand(~used(cand));
        if isempty(cand), break; end
        path = s0; u = s0;
        while true
            c = adj(u, adj(u, :) > 0); c = c(~used(c));
            if isempty(c), break; end
            used(c(1)) = true;
            sg = seg(c(1), :);
            u = sg(sg ~= u); if isempty(u), u = sg(1); end
            path(end + 1) = u; %#ok<AGROW>
            if u == s0, break; end
        end
        L{end + 1} = Pt(path, :); %#ok<AGROW>
    end
end
end
