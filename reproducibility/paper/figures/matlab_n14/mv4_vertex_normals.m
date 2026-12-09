function Nv = mv4_vertex_normals(V, F)
% MV4_VERTEX_NORMALS  Area-weighted vertex normals, oriented outward (away from the mesh centroid on average).
fn = cross(V(F(:, 2), :) - V(F(:, 1), :), V(F(:, 3), :) - V(F(:, 1), :), 2);
Nv = zeros(size(V));
for j = 1:3
    Nv = Nv + accumarray([repmat(F(:, j), 3, 1), kron((1:3)', ones(size(F, 1), 1))], fn(:), size(V));
end
Nv = Nv ./ max(vecnorm(Nv, 2, 2), eps);
if mean(dot(Nv, V - mean(V, 1), 2)) < 0
    Nv = -Nv;
end
end
