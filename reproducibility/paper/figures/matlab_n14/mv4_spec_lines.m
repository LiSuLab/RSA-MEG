function spec = mv4_spec_lines(spec, L, color, lw, dash)
% MV4_SPEC_LINES  Vector polylines. L: cell array of K x 2 arrays [x y] in mm from the top-left (K >= 2);
% color RGB 0-1; lw in pt; dash [] (solid) or [on off] in pt (pattern runs continuously along each polyline).
if nargin < 5, dash = []; end
if ~iscell(L), L = {L}; end
L = L(cellfun(@(p) size(p, 1) >= 2, L));
if isempty(L), return; end
it.type = 'lines';
it.polylines = cellfun(@(p) round(p, 5), L, 'UniformOutput', false);
it.color = color;
it.lw = lw;
it.dash = dash;
spec.items{end + 1} = it;
end
