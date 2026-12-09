function spec = mv4_spec_markers(spec, xy, size_pt, face, edge, lw)
% MV4_SPEC_MARKERS  Circle markers at xy (n x 2, mm from the top-left); size_pt = diameter in pt (as MATLAB
% MarkerSize and matplotlib markersize for 'o'); face / edge = RGB 0-1 or 'none'; lw = edge width in pt.
if isempty(xy), return; end
it.type = 'markers';
it.xy = round(xy, 5);
if size(xy, 1) == 1, it.xy = {it.xy}; end       % keep a list of points in JSON
it.size = size_pt;
it.face = face;
it.edge = edge;
it.lw = lw;
spec.items{end + 1} = it;
end
