function outl = v4_cluster_outl(sets, styles)
% V4_CLUSTER_OUTL  Cluster outlines (v3 rule, MAP_SPEC_V4 1.6): ink 0.6 pt, solid = FWER p < alpha, dashed (1.6/1.0 pt)
% = the largest cluster where none reaches alpha; 0.5 iso-line of the interpolated cluster indicator, no smoothing.
%   sets: K x 5124 logical; styles: cellstr of 'solid' / 'dashed' (K entries).
S = mv4_style();
C = v4_cfg();
if ischar(styles), styles = cellstr(styles); end
outl = struct('ico', {}, 'level', {}, 'color', {}, 'lw', {}, 'dash', {}, 'smooth', {}, 'tag', {});
assert(size(sets, 1) == numel(styles), 'cluster sets and styles differ in number');
for k = 1:size(sets, 1)
    st = strtrim(styles{k});
    assert(any(strcmp(st, {'solid', 'dashed'})), 'unknown outline style %s', st);
    if strcmp(st, 'dashed'), ds = C.dash; else, ds = []; end
    outl(end + 1) = struct('ico', double(sets(k, :)'), 'level', 0.5, 'color', S.ink, 'lw', C.lw_outline, ...
        'dash', ds, 'smooth', 0, 'tag', sprintf('cluster %d (%s)', k, st)); %#ok<AGROW>
end
end
