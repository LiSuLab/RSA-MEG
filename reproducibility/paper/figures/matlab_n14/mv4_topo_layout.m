function L = mv4_topo_layout(label, pos_mm, outline_factor)
% MV4_TOPO_LAYOUT  2-D topographic layout from 3-D sensor positions with FieldTrip.
%
% Projection (documented for the legend/Methods):
%   1. a least-squares sphere is fitted to the sensor positions of this sensor type (centre c, radius r);
%   2. positions are centred on c and passed to FT_PREPARE_LAYOUT (cfg.projection = 'polar', cfg.rotate = 0):
%      FieldTrip's 'polar' projection (private/elproj.m) is the azimuthal equidistant projection about the
%      +z axis: a sensor at polar angle theta (from the sphere's vertex) and azimuth phi is placed at
%      theta * [cos(phi) sin(phi)]. Device/head axes: +x right, +y anterior (nose up), +z up;
%   3. the layout is divided by pi/2, so the fitted sphere's equator lies at radius 1 (sensors below the
%      equator lie beyond 1; the same positions as the v3 figlib.sensor_xy up to the scale factor r);
%   4. the head outline (FieldTrip's 'circle' outline: circle, nose, ears) is scaled so that the circle has
%      radius R = outline_factor * (largest sensor radius) [plan v4 fix A: outline_factor = 1.04], so every
%      sensor lies inside it; the interpolation mask is the same circle.
% FieldTrip's own default circle scaling (separate x and y scale factors) is NOT used (cfg.outline = 'no'),
% because it distorts the layout; positions are only scaled isotropically.
if nargin < 3, outline_factor = 1.04; end
label = cellstr(label(:));
n = numel(label);
[c, r] = mv4_sphere_fit(pos_mm);
q = pos_mm - c;
elec = [];
elec.label = label;
elec.elecpos = q;
elec.chanpos = q;
elec.unit = 'mm';
cfg = [];
cfg.elec = elec;
cfg.rotate = 0;              % positions are already +x right, +y anterior
cfg.projection = 'polar';
cfg.outline = 'no';
cfg.mask = 'no';
cfg.skipscale = 'yes';
cfg.skipcomnt = 'yes';
cfg.overlap = 'keep';
cfg.feedback = 'no';
lay = ft_prepare_layout(cfg);
[i1, i2] = match_str(label, lay.label);
assert(numel(i1) == n, 'layout lost channels');
pos2 = nan(n, 2);
pos2(i1, :) = lay.pos(i2, :) / (pi / 2);
% unit test: same as the direct azimuthal-equidistant formula
th = acos(max(-1, min(1, q(:, 3) ./ vecnorm(q, 2, 2))));
ph = atan2(q(:, 2), q(:, 1));
direct = (th / (pi / 2)) .* [cos(ph) sin(ph)];
L.check_maxdiff_vs_direct_formula = max(abs(pos2(:) - direct(:)));
assert(L.check_maxdiff_vs_direct_formula < 1e-12, 'FieldTrip polar projection differs from the direct formula');
% FieldTrip's own head outline shape (unit-diameter circle + nose + ears), scaled to radius R
cfg2 = cfg; cfg2.outline = 'circle'; cfg2.mask = 'circle';
lay2 = ft_prepare_layout(cfg2);
rad = vecnorm(pos2, 2, 2);
R = outline_factor * max(rad);
L.outline = cellfun(@(o) o * (R / 0.5), lay2.outline, 'UniformOutput', false);
L.mask = cellfun(@(o) o * (R / 0.5), lay2.mask, 'UniformOutput', false);
L.label = label;
L.pos2 = pos2;
L.R = R;
L.radius = rad;
L.sphere_centre_mm = c;
L.sphere_radius_mm = r;
L.n_beyond_equator = sum(rad > 1);
L.max_radius = max(rad);
L.outline_factor = outline_factor;
L.projection = ['least-squares sphere fit to the sensor positions; FieldTrip ft_prepare_layout cfg.projection=''polar'' ' ...
    '(azimuthal equidistant about the sphere vertex) on sphere-centred positions; scaled so the sphere equator has radius 1; ' ...
    sprintf('head outline radius R = %.2f x largest sensor radius; colour interpolated inside the outline only', outline_factor)];
end
