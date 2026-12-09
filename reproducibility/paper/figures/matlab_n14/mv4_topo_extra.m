function [xe, ye, ve, info] = mv4_topo_extra(x, y, v, R)
% MV4_TOPO_EXTRA  Pseudo-points outside the head outline for bounded extrapolation to the outline,
% re-implementing MNE-Python 1.10 topomap 'head' extrapolation (mne/viz/topomap.py _get_extra_points with
% extrapolate='head', and _GridData.set_values with border='mean'):
%   distance = median length of the Delaunay edges (vertex 1-2 and 2-3 of every sensor triangle);
%   n = max(12, round(2*pi / asin(min(distance / R, 1)))) points on a circle of radius 1.1 * R + distance;
%   each pseudo-point takes the mean value of the sensors that are its Delaunay neighbours in the
%   triangulation of sensors + pseudo-points (points without sensor neighbours take the mean of the others).
% The extrapolated values are therefore bounded by the sensor values (no spline overshoot).
x = x(:); y = y(:); v = double(v(:));
tri = delaunay(x, y);
e = [tri(:, [1 2]); tri(:, [2 3])];
distance = median(hypot(x(e(:, 1)) - x(e(:, 2)), y(e(:, 1)) - y(e(:, 2))));
ang = asin(min(distance / R, 1));
n = max(12, round(2 * pi / ang));
th = linspace(0, 2 * pi, n + 1); th(end) = [];
rr = 1.1 * R + distance;
xe = rr * cos(th(:)); ye = rr * sin(th(:));
ns = numel(x);
T = delaunay([x; xe], [y; ye]);
ve = nan(n, 1);
used = false(n, 1);
for k = 1:n
    id = ns + k;
    nb = unique(T(any(T == id, 2), :));
    nb = nb(nb <= ns);
    if ~isempty(nb)
        ve(k) = mean(v(nb));
        used(k) = true;
    end
end
if ~all(used) && any(used)
    ve(~used) = mean(ve(used));
end
info.distance = distance; info.n = n; info.radius = rr; info.n_without_sensor_neighbours = sum(~used);
end
