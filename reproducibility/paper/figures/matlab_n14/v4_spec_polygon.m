function spec = v4_spec_polygon(spec, xy, face, edge, lw)
% V4_SPEC_POLYGON  Closed polygon (n x 2 mm, top-left origin); face / edge RGB 0-1 or 'none'; lw in pt.
it.type = 'polygon';
it.xy = round(xy, 5);
it.face = face;
it.edge = edge;
it.lw = lw;
spec.items{end + 1} = it;
end
