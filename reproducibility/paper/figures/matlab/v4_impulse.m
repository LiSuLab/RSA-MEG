function v4_impulse()
% V4_IMPULSE  Impulse response of the outline smoothing used for display (S1 m7; MAP_SPEC_V4 A5, 1.6): 20 iterations
% of lazy 1-ring averaging, f <- 0.5 f + 0.5 Asm f (Asm = 1-ring mean operator of MV4_FSAVG), on the 163,842-vertex
% fsaverage lh mesh, applied to 50 single-vertex impulses at seeded random vertices. Per impulse and surface
% (lh.white, lh.inflated): sigma = sqrt(sum f r^2 / (2 sum f)) with r the Euclidean distance to the seed (second
% moment of a 2-D Gaussian), FWHM = 2 sqrt(2 ln 2) sigma, and a direct half-maximum FWHM = 2 sqrt(A / pi) with A the
% area of the vertices at f >= 0.5 max f (vertex area = one third of the adjacent face areas). Writes
% $F/maps/values/impulse_fwhm.json (numbers for EXEC-PIPE keying; nothing is printed on a panel).
t0 = mv4_utc();
P = mv4_setup();
P4 = v4_paths();
C = v4_cfg();
G = mv4_fsavg();
g = G.lh;
F = g.faces;
nv = size(g.inflated, 1);
[vw, fw] = read_surf(fullfile(P.fsurf, 'lh.white'));
assert(isequal(fw + 1, F));
surfs = struct('white', vw, 'inflated', g.inflated);
seed_rng = 20261208;
rng(seed_rng, 'twister');
n_imp = 50;
seeds = sort(randperm(nv, n_imp));
nit = C.smooth_iter;
k2 = 2 * sqrt(2 * log(2));
res = struct();
for sn = fieldnames(surfs)'
    X = surfs.(sn{1});
    e = [F(:, [1 2]); F(:, [2 3]); F(:, [3 1])];
    e = unique(sort(e, 2), 'rows');
    elen = sqrt(sum((X(e(:, 1), :) - X(e(:, 2), :)).^2, 2));
    fa = 0.5 * sqrt(sum(cross(X(F(:, 2), :) - X(F(:, 1), :), X(F(:, 3), :) - X(F(:, 1), :), 2).^2, 2));
    va = accumarray(F(:), repmat(fa / 3, 3, 1), [nv 1]);
    sig = zeros(n_imp, 1); fwhm_hm = zeros(n_imp, 1); nhm = zeros(n_imp, 1); peak_at_seed = false(n_imp, 1);
    for i = 1:n_imp
        f = zeros(nv, 1); f(seeds(i)) = 1;
        for it = 1:nit, f = 0.5 * f + 0.5 * (g.Asm * f); end
        r2 = sum((X - X(seeds(i), :)).^2, 2);
        sig(i) = sqrt(sum(f .* r2) / (2 * sum(f)));
        [fm, im] = max(f);
        peak_at_seed(i) = (im == seeds(i));
        hm = f >= 0.5 * fm;
        nhm(i) = sum(hm);
        fwhm_hm(i) = 2 * sqrt(sum(va(hm)) / pi);
    end
    res.(sn{1}) = struct('mean_edge_mm', mean(elen), 'median_edge_mm', median(elen), ...
        'sigma_mm', summ(sig), 'fwhm_from_sigma_mm', summ(k2 * sig), 'fwhm_halfmax_area_mm', summ(fwhm_hm), ...
        'n_vertices_at_halfmax', summ(nhm), 'peak_at_seed_all', all(peak_at_seed));
end
O = struct();
O.schema = 'mv4-impulse-1';
O.purpose = 'Impulse response of the outline smoothing for display (S1 m7); numbers for EXEC-PIPE keying, none printed on a panel';
O.key = 'NEEDS_KEY';
O.operator = sprintf('%d iterations of f <- 0.5 f + 0.5 Asm f; Asm = 1-ring mean (row-normalised vertex adjacency) of the fsaverage lh mesh', nit);
O.mesh = struct('surface_operator', 'fsaverage lh face list (163,842 vertices)', 'n_vertices', nv, 'n_faces', size(F, 1), ...
    'distance_surfaces', {{'lh.white', 'lh.inflated'}});
O.applies_to = 'truth / point-spread outlines (Fig2e, FigS8) and the half-maximum and patch outlines (Fig3a), before the 0.5 iso-line';
O.method = struct('impulses', n_imp, 'rng', sprintf('MATLAB rng(%d, ''twister''), sort(randperm(%d, %d))', seed_rng, nv, n_imp), ...
    'seeds_1based', seeds, 'sigma', 'sqrt(sum f r^2 / (2 sum f)), r = Euclidean distance to the seed vertex', ...
    'fwhm_from_sigma', sprintf('%.6f x sigma', k2), ...
    'fwhm_halfmax_area', '2 sqrt(A / pi), A = summed vertex area (one third of adjacent faces) where f >= 0.5 max f');
O.smooth_iter_cfg = struct('name', 'smooth_iter', 'value', nit);
O.results = res;
O.provenance = mv4_prov(fullfile(P.code, 'v4_impulse.m'), [G.files, {fullfile(P.fsurf, 'lh.white')}], t0);
od = fullfile(P4.maps, 'values');
if ~exist(od, 'dir'), mkdir(od); end
out = fullfile(od, 'impulse_fwhm.json');
fid = fopen(out, 'w'); fwrite(fid, unicode2native(jsonencode(O, 'PrettyPrint', true), 'UTF-8')); fclose(fid);
fprintf('%s\nwhite sigma %.3f mm, FWHM %.3f / %.3f mm; inflated sigma %.3f mm\n', out, res.white.sigma_mm.mean, ...
    res.white.fwhm_from_sigma_mm.mean, res.white.fwhm_halfmax_area_mm.mean, res.inflated.sigma_mm.mean);
end

function s = summ(x)
x = x(:);
xs = sort(x);
s = struct('mean', mean(x), 'sd', std(x), 'median', median(x), 'min', xs(1), 'max', xs(end), 'n', numel(x));
end
