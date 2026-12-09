function r2minor_check()
% R2MINOR_CHECK  R2-MINOR-1 acceptance (EXEC-FIG, stage 1): after fig1d_proto / fig2e_proto were re-run with the
% patched wording, compare every regenerated raster (decoded pixels) and the saved value files with the passed
% copies in work/r2minor/passed. Writes work/r2minor/r2minor_check.json.
P = mv4_paths();
B = fullfile(P.work, 'r2minor', 'passed');
R = struct('rasters', {{}}, 'mats', {{}});
d = dir(fullfile(B, 'rasters', '*.png'));
for k = 1:numel(d)
    a = imread(fullfile(d(k).folder, d(k).name));
    f2 = fullfile(P.work, 'rasters', d(k).name);
    b = imread(f2);
    R.rasters{end + 1} = struct('file', d(k).name, 'pixels_equal', isequaln(a, b), 'md5_passed', mv4_md5(fullfile(d(k).folder, d(k).name)), ...
        'md5_regenerated', mv4_md5(f2));
end
A = load(fullfile(B, 'fig1d_values.mat')); N = load(fullfile(P.work, 'fig1d_values.mat'));
dv = {};                                   % fields of vals that differ (NaN-aware comparison)
if isstruct(A.vals)
    fn = union(fieldnames(A.vals), fieldnames(N.vals));
    for i = 1:numel(fn)
        if ~isfield(A.vals, fn{i}) || ~isfield(N.vals, fn{i}) || ~isequaln(strip_md5(A.vals.(fn{i})), strip_md5(N.vals.(fn{i})))
            dv{end + 1} = fn{i}; %#ok<AGROW>
        end
    end
end
% the raster record (mv4_spec_image) carries the PNG md5, which changes with the tIME chunk; the pixels are compared above
R.mats{end + 1} = struct('file', 'fig1d_values.mat', 'vals_equal', isempty(dv), 'vals_fields_differing', {dv}, ...
    'compared', 'every field; raster.md5 excluded (PNG tIME chunk), raster pixels compared separately', ...
    'R_equal_except_head_sentence', isequaln(rmfield(A.R, 'head_positions'), rmfield(N.R, 'head_positions')));
for m = {'meg', 'eeg'}
    A = load(fullfile(B, ['fig2e_rendered_' m{1} '.mat'])); N = load(fullfile(P.work, ['fig2e_rendered_' m{1} '.mat']));
    R.mats{end + 1} = struct('file', ['fig2e_rendered_' m{1} '.mat'], 'rec_equal', isequaln(A.rec, N.rec), ...
        'others_equal', isequaln(A.lut, N.lut) && isequaln(A.clim_, N.clim_) && isequaln(A.tdisp, N.tdisp));
end
R.n_rasters = numel(R.rasters);
R.all_pixels_equal = all(cellfun(@(x) x.pixels_equal, R.rasters));
R.all_values_equal = R.mats{1}.vals_equal && R.mats{1}.R_equal_except_head_sentence && R.mats{2}.rec_equal && R.mats{3}.rec_equal ...
    && R.mats{2}.others_equal && R.mats{3}.others_equal;
R.utc = mv4_utc();
fid = fopen(fullfile(P.work, 'r2minor', 'r2minor_check.json'), 'w');
fwrite(fid, unicode2native(jsonencode(R, 'PrettyPrint', true), 'UTF-8')); fclose(fid);
fprintf('rasters %d, pixels equal %d, values equal %d\n', R.n_rasters, R.all_pixels_equal, R.all_values_equal);
assert(R.all_pixels_equal && R.all_values_equal, 'R2-MINOR-1 acceptance failed');
end

function x = strip_md5(x)
% STRIP_MD5  Remove the raster file md5 (tIME chunk) before comparing a topography value record.
if isstruct(x) && isfield(x, 'raster') && isstruct(x.raster) && isfield(x.raster, 'md5')
    x.raster = rmfield(x.raster, 'md5');
end
end
