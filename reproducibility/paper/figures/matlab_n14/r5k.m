function k = r5k(k)
% R5K  MATLAB mirror of r5map.py (EXEC-PIPE 2026-12-09, registry batch R5) for the keys written by v4_fig1d.m and
% v4_fig4c.m in figures/matlab_v4/code_m14: rerun group-file keys -> real.<stem>.<path with dots>; chk.fig.{fig1d,
% fig4c,maxwell}.* -> real.fig.*; NEEDS_KEY and empty keys unchanged; any other key is an error.
if isempty(k) || strcmp(k, 'NEEDS_KEY') || startsWith(k, 'real.'), return; end
tok = regexp(k, '^num:results_remote/real/group/(group_sensor|group_sensor_sl|group_fig3b|group_fusion|group_c4|group_source|group_srcregr|group_theory_models)\.json:(.+)$', 'tokens', 'once');
if ~isempty(tok)
    parts = regexprep(strsplit(tok{2}, '/'), '[^A-Za-z0-9_+~-]', '~');
    k = ['real.' tok{1} '.' strjoin(parts, '.')];
    return
end
pre = {'chk.fig.fig1d.', 'chk.fig.fig4c.', 'chk.fig.maxwell.'};
for i = 1:numel(pre)
    if startsWith(k, pre{i}), k = ['real.fig.' k(numel('chk.fig.') + 1:end)]; return; end
end
error('r5k: no R5 rule for key %s', k);
end
