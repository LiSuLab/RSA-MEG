function [spec, lab] = v4_cluster_key(spec, x, y, alpha)
% V4_CLUSTER_KEY  Two-line outline key at (x, y) mm (top-left): solid = "cluster, FWER p < alpha"; dashed = "largest
% cluster, all p >= alpha". Lines 5 mm, ink 0.6 pt; text 6 pt. lab: the two key labels (for the alpha record).
S = mv4_style();
C = v4_cfg();
a = mv4_fmt(alpha);
lab = {['cluster, FWER p < ' a], ['largest cluster, all p ' char(8805) ' ' a]};
ds = {[], C.dash};
for k = 1:2
    yy = y + 1.0 + (k - 1) * 3.0;
    spec = mv4_spec_lines(spec, {[x yy; x + 5 yy]}, S.ink, C.lw_outline, ds{k});
    spec = mv4_spec_text(spec, x + 6, yy, lab{k}, 'size', S.fs_tick, 'ha', 'left', 'va', 'center');
end
end
