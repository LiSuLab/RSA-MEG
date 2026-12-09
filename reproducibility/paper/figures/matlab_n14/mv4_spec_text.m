function spec = mv4_spec_text(spec, x, y, str, varargin)
% MV4_SPEC_TEXT  Text item at (x, y) mm from the top-left. Options (name/value): size (pt), weight
% ('normal'|'bold'), color (RGB 0-1), ha ('left'|'center'|'right'), va ('top'|'center'|'bottom'|'baseline'),
% rotation (deg, counter-clockwise). Multi-line text: newline characters.
S = mv4_style();
it = struct('type', 'text', 'x', x, 'y', y, 'str', str, 'size', S.fs_label, 'weight', 'normal', ...
    'color', S.ink, 'ha', 'center', 'va', 'center', 'rotation', 0);
for k = 1:2:numel(varargin)
    it.(lower(varargin{k})) = varargin{k + 1};
end
spec.items{end + 1} = it;
end
