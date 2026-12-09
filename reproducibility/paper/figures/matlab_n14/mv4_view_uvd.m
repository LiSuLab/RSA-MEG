function [u, v, d, w] = mv4_view_uvd(X, hemi, viewname)
% MV4_VIEW_UVD  Orthographic screen coordinates of 3-D points (FreeSurfer surface RAS, mm) for a view:
%   u = screen right, v = screen up, d = depth (smaller = nearer the camera), w = unit vector toward the camera.
%   lh lateral / rh medial: camera at -x (left), screen right = posterior (-y), up = +z;
%   lh medial / rh lateral: camera at +x (right), screen right = anterior (+y), up = +z.
% (Same views as the previous MATLAB view(-90, 0) / view(90, 0) cameras and as CHK-FIG's view_uvd.)
switch [hemi '_' viewname]
    case {'lh_lateral', 'rh_medial'}
        u = -X(:, 2); v = X(:, 3); d = X(:, 1); w = [-1 0 0];
    case {'lh_medial', 'rh_lateral'}
        u = X(:, 2); v = X(:, 3); d = -X(:, 1); w = [1 0 0];
    otherwise
        error('unknown view %s %s', hemi, viewname);
end
end
