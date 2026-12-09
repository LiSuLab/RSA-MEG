function [c, r] = mv4_sphere_fit(p)
% MV4_SPHERE_FIT  Least-squares sphere through 3-D points (same algebra as figlib.sensor_xy):
%   |p - c|^2 = r^2  <=>  2 p.c + (r^2 - |c|^2) = |p|^2, linear in (c, r^2 - |c|^2).
A = [2 * p, ones(size(p, 1), 1)];
b = sum(p .^ 2, 2);
sol = A \ b;
c = sol(1:3)';
r = sqrt(sol(4) + sum(c .^ 2));
end
