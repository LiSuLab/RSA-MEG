function f = mv4_spec_write(spec, extra)
% MV4_SPEC_WRITE  Write the spec (plus provenance / extra fields) to work/spec/<stem>.json for mv4_compose.py.
P = mv4_paths();
d = fullfile(P.work, 'spec');
if ~exist(d, 'dir'), mkdir(d); end
J = rmfield(spec, 'raster_dir');
if nargin > 1
    fn = fieldnames(extra);
    for k = 1:numel(fn), J.(fn{k}) = extra.(fn{k}); end
end
f = fullfile(d, [spec.stem '.json']);
fid = fopen(f, 'w'); fwrite(fid, jsonencode(J, 'PrettyPrint', false)); fclose(fid);
end
