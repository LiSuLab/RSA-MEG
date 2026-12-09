function G = mv4_fsavg()
% MV4_FSAVG  fsaverage geometry for the cortex renderer, read with FieldTrip's readers (independent of the
% Python figure code): FreeSurfer surfaces (external/freesurfer read_surf/read_curv: ?h.inflated, ?h.pial,
% ?h.sphere, ?h.sulc) and the ico4 source space of every v3 map (external/mne mne_read_source_spaces,
% fsaverage-ico4-src.fif). Map vertex order (v3 figlib.fsavg): lh vertno then rh vertno; here vertno = 1..2562
% in both hemispheres (asserted), i.e. map index k <-> lh vertex k, map index 2562 + k <-> rh vertex k.
persistent cache
if ~isempty(cache), G = cache; return; end
P = mv4_paths();
ft_hastoolbox('freesurfer', 1);
ft_hastoolbox('mne', 1);
src = mne_read_source_spaces(P.src);
hs = {'lh', 'rh'}; ids = [101 102];
for k = 1:2
    h = hs{k};
    assert(double(src(k).id) == ids(k), 'source space %d is not %s', k, h);
    [vi, fi] = read_surf(fullfile(P.fsurf, [h '.inflated']));
    [vp, fp] = read_surf(fullfile(P.fsurf, [h '.pial']));
    [vs, fs] = read_surf(fullfile(P.fsurf, [h '.sphere']));
    assert(min(fi(:)) == 0 && isequal(fi, fp) && isequal(fi, fs), 'face lists differ or are not 0-based');
    F = fi + 1;
    sulc = read_curv(fullfile(P.fsurf, [h '.sulc']));
    vno = double(src(k).vertno(:));
    assert(isequal(vno, (1:2562)'), 'ico4 vertno is not 1..2562');
    tris = double(src(k).use_tris);
    assert(min(tris(:)) == 1 && max(tris(:)) == 2562 && size(tris, 1) == 5120, 'unexpected use_tris');
    [W, winfo] = mv4_ico_interp(vs, tris, 2562);
    [vw, ~] = read_surf(fullfile(P.fsurf, [h '.white']));
    nv = size(vi, 1);
    A = sparse(F(:, [1 2 3 2 3 1]), F(:, [2 3 1 1 2 3]), 1, nv, nv);
    A = double(A > 0);
    Asm = spdiags(1 ./ sum(A, 2), 0, nv, nv) * A;        % 1-ring mean operator (outline smoothing)
    G.(h) = struct('inflated', vi, 'pial', vp, 'sphere', vs, 'faces', F, 'sulc', sulc(:), 'ico_tris', tris, ...
        'W', W, 'winfo', rmfield(winfo, {'T', 'B'}), 'offset', (k - 1) * 2562, 'n_ico', 2562, ...
        'src_rr_ico_mm', 1000 * double(src(k).rr(1:2562, :)), 'Asm', Asm, ...
        'src_rr_vs_white_maxdiff_mm', max(abs(1000 * double(src(k).rr) - vw), [], 'all'));
end
G.files = {P.src, fullfile(P.fsurf, 'lh.inflated'), fullfile(P.fsurf, 'rh.inflated'), fullfile(P.fsurf, 'lh.pial'), ...
    fullfile(P.fsurf, 'rh.pial'), fullfile(P.fsurf, 'lh.sphere'), fullfile(P.fsurf, 'rh.sphere'), ...
    fullfile(P.fsurf, 'lh.sulc'), fullfile(P.fsurf, 'rh.sulc'), fullfile(P.fsurf, 'lh.white'), fullfile(P.fsurf, 'rh.white')};
cache = G;
end
