function tests = test_v03_defaults
%TEST_V03_DEFAULTS Tests of the RSA-MEEG 0.3 defaults and of the MATLAB 0.3 analyses.
%   The MATLAB results are compared with the Python output stored in the cross-language fixture
%   python/tests/fixtures/v03_cross_language.json. All data are TEST data: the integer cubic congruential
%   generator of python/tests/v03_fixture.py, reproduced exactly below.
%
%   Tolerances of the comparison with Python (stated before the run, from the precision of each computation):
%     U1 (both float64)                                  relative 1e-9
%     U3 (Python averages U1 with float32 weights)       relative 1e-6
%     M1 and M2d maps (Python ranks float32 distances)   absolute 1e-5 on Spearman rho
%     sensor crossnobis (Python whitens with float32 W)  1e-5 of the largest absolute distance
%     sensor correlation distance, LW shrinkage          absolute 1e-9
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
testCase.TestData.root = root;
testCase.TestData.fx = jsondecode(fileread(fullfile(root, 'python', 'tests', 'fixtures', 'v03_cross_language.json')));
end

% ------------------------------------------------------------------------------------------------- defaults
function test_version_and_recommended_settings(testCase)
d = rsa_meeg.defaults;
verifyEqual(testCase, rsa_meeg.version, '0.3.0');
verifyEqual(testCase, d.version, '0.3.0');
verifyEqual(testCase, d.meg_source_searchlight_method, 'M1');
verifyEqual(testCase, d.source_searchlight_methods, {'M1','M2d','M2e'});
verifyEqual(testCase, d.source_companion_map, struct('meg','U3','eeg','U3'));
verifyEqual(testCase, d.source_crossnobis_normalisation, 'diagonal');
verifyEqual(testCase, d.sensor_roi_distance, 'crossnobis');
verifyEqual(testCase, d.sensor_roi_normalisation, 'full');
verifyEqual(testCase, d.sensor_roi_also_report, {'correlation'});
verifyTrue(testCase, any(strcmp(d.eeg_experiment_a_outcome, d.eeg_outcomes)));
verifyEqual(testCase, d.method_names.M1, 'correlation RSA');
verifyEqual(testCase, d.method_names.M2d, 'crossnobis with diagonal normalisation');
verifyEqual(testCase, d.method_names.U1, 'cross-validated ANOVA map');
verifyEqual(testCase, d.method_names.U3, 'neighbourhood ANOVA map');
verifyEqual(testCase, d.method_names.U2, 'encoding model');
end

function test_python_and_matlab_constants_agree(testCase)
src = fileread(fullfile(testCase.TestData.root, 'python', 'rsa_meeg', 'defaults.py'));
tok = regexp(src, '(?m)^EEG_EXPERIMENT_A_OUTCOME = "([A-Za-z0-9]+)"$', 'tokens');
verifyEqual(testCase, numel(tok), 1);
verifyEqual(testCase, tok{1}{1}, rsa_meeg.defaults().eeg_experiment_a_outcome);
m = fileread(fullfile(testCase.TestData.root, '+rsa_meeg', 'defaults.m'));
verifyEqual(testCase, numel(regexp(m, '(?m)^d\.eeg_experiment_a_outcome = ''[A-Za-z0-9]+'';$')), 1);
end

function test_source_method_for_every_outcome(testCase)
for o = {'pending','undetermined','tie'}
    verifyError(testCase, @() rsa_meeg.source_method('eeg', [], o{1}), 'rsa_meeg:defaults:EEGMethodRequired');
end
for o = {'M1','M2d'}
    verifyEqual(testCase, rsa_meeg.source_method('eeg', [], o{1}), o{1});
end
for o = {'pending','M1','M2d','undetermined','tie'}
    verifyEqual(testCase, rsa_meeg.source_method('meg', [], o{1}), 'M1');
    for m = {'M1','M2d','M2e'}                        % an explicit method always works
        verifyEqual(testCase, rsa_meeg.source_method('eeg', m{1}, o{1}), m{1});
        verifyEqual(testCase, rsa_meeg.source_method('meg', m{1}, o{1}), m{1});
    end
end
for mod = {'meg','eeg'}
    verifyError(testCase, @() rsa_meeg.source_method(mod{1}, 'M2'), 'rsa_meeg:defaults:FullNormalisationInSource');
    verifyError(testCase, @() rsa_meeg.source_method(mod{1}, 'full'), 'rsa_meeg:defaults:FullNormalisationInSource');
    verifyError(testCase, @() rsa_meeg.source_method(mod{1}, 'U1'), 'rsa_meeg:defaults:Method');
    verifyError(testCase, @() rsa_meeg.source_method(mod{1}, 'crossnobis'), 'rsa_meeg:defaults:Method');
end
verifyError(testCase, @() rsa_meeg.source_method('fmri', 'M1'), 'rsa_meeg:defaults:Modality');
verifyError(testCase, @() rsa_meeg.source_method('eeg', [], 'later'), 'rsa_meeg:defaults:Outcome');
end

function test_eeg_without_method_follows_the_constant(testCase)
d = rsa_meeg.defaults;
if any(strcmp(d.eeg_experiment_a_outcome, {'M1','M2d'}))
    verifyEqual(testCase, rsa_meeg.source_method('eeg'), d.eeg_experiment_a_outcome);
else
    verifyError(testCase, @() rsa_meeg.source_method('eeg'), 'rsa_meeg:defaults:EEGMethodRequired');
end
end

function test_one_line_switch_sets_the_eeg_default(testCase)
% Apply the one-line change to a copy of the defaults (shadowing the package version) for each outcome.
root = testCase.TestData.root;
src = fileread(fullfile(root, '+rsa_meeg', 'defaults.m'));
cur = rsa_meeg.defaults().eeg_experiment_a_outcome;
for c = {{'M1','M1'}, {'M2d','M2d'}, {'tie',''}, {'undetermined',''}}
    outcome = c{1}{1}; want = c{1}{2};
    tmp = tempname; pkg = fullfile(tmp, '+rsa_meeg'); mkdir(pkg);
    new = regexprep(src, '(?m)^d\.eeg_experiment_a_outcome = ''[A-Za-z0-9]+'';$', ...
        sprintf('d.eeg_experiment_a_outcome = ''%s'';', outcome), 'once');
    a = splitlines(src); b = splitlines(new);
    verifyEqual(testCase, numel(a), numel(b));
    verifyEqual(testCase, sum(~strcmp(a, b)), double(~strcmp(cur, outcome)));
    fid = fopen(fullfile(pkg, 'defaults.m'), 'w'); fwrite(fid, new); fclose(fid);
    addpath(tmp); rehash path;
    cleanup = onCleanup(@() remove_shadow(tmp));
    verifyTrue(testCase, startsWith(which('rsa_meeg.defaults'), tmp));
    verifyEqual(testCase, rsa_meeg.defaults().eeg_experiment_a_outcome, outcome);
    if isempty(want)
        verifyError(testCase, @() rsa_meeg.source_method('eeg'), 'rsa_meeg:defaults:EEGMethodRequired');
    else
        verifyEqual(testCase, rsa_meeg.source_method('eeg'), want);
    end
    clear cleanup
    verifyFalse(testCase, startsWith(which('rsa_meeg.defaults'), tmp));
end
verifyEqual(testCase, rsa_meeg.defaults().eeg_experiment_a_outcome, cur);
end

function remove_shadow(tmp)
rmpath(tmp); rehash path;
if exist(tmp, 'dir'), rmdir(tmp, 's'); end
end

function test_defaults_table_equals_python_json(testCase)
J = jsondecode(fileread(fullfile(testCase.TestData.root, 'docs', 'defaults_table.json')));
d = rsa_meeg.defaults;
verifyEqual(testCase, J.rsa_meeg_version, rsa_meeg.version);
verifyEqual(testCase, J.eeg_experiment_a_outcome, d.eeg_experiment_a_outcome);
rows = rsa_meeg.defaults_table;
verifyEqual(testCase, numel(rows), numel(J.rows));
verifyEqual(testCase, J.columns(:)', {'setting','MEG','EEG','python','matlab'});
for k = 1:numel(rows)
    for f = {'setting','MEG','EEG','python','matlab'}
        verifyEqual(testCase, rows(k).(f{1}), J.rows(k).(f{1}), sprintf('row %d, %s', k, f{1}));
    end
end
verifyEqual(testCase, rsa_meeg.defaults_table('M2d'), set_eeg(rows, 'crossnobis with diagonal normalisation (M2d)'));
verifyEqual(testCase, rsa_meeg.defaults_table('M1'), set_eeg(rows, 'correlation RSA (M1)'));
r = rsa_meeg.defaults_table('tie');
verifyTrue(testCase, contains(r(1).EEG, 'EEG default status: tie'));
verifyError(testCase, @() rsa_meeg.defaults_table('later'), 'rsa_meeg:defaults:Outcome');
end

function rows = set_eeg(rows, txt)
rows(1).EEG = txt;
end

function test_experimental_fusion_warns(testCase)
f = verifyWarning(testCase, @() rsa_meeg.experimental_distance_sum_fusion({ones(2, 3), 2 * ones(2, 3)}, [2 4]), ...
    'rsa_meeg:experimental');
verifyEqual(testCase, f, ones(2, 3) * 3 / 6, 'AbsTol', 1e-15);
w = warning('off', 'rsa_meeg:experimental'); restore = onCleanup(@() warning(w));
verifyError(testCase, @() rsa_meeg.experimental_distance_sum_fusion({ones(2, 3)}, 2), 'rsa_meeg:experimental:Inputs');
verifyError(testCase, @() rsa_meeg.experimental_distance_sum_fusion({ones(2, 3), ones(3, 2)}, [2 2]), ...
    'rsa_meeg:experimental:Inputs');
end

% ------------------------------------------------------------------------------------------------- against Python
function test_source_searchlight_matches_python(testCase)
[Y, model, nb] = source_data(testCase.TestData.fx);
s = testCase.TestData.fx.source;
verifyEqual(testCase, model, s.model_rdm(:), 'RelTol', 1e-10);
a = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'meg');
b = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'eeg', 'Method', 'M2d', 'Companion', false);
verifyEqual(testCase, a.method, 'M1');
verifyEqual(testCase, a.companion_name, 'neighbourhood ANOVA map (U3)');
verifyFalse(testCase, isfield(b, 'companion'));
e = s.expected;
verifyEqual(testCase, a.U1, e.U1(:), 'RelTol', 1e-9);
verifyEqual(testCase, a.companion, e.U3(:), 'RelTol', 1e-6);
verifyEqual(testCase, a.map, e.M1(:), 'AbsTol', 1e-5);
verifyEqual(testCase, b.map, e.M2d(:), 'AbsTol', 1e-5);
% the tolerances separate the methods: M1 and M2d maps differ by far more than the tolerance
verifyGreaterThan(testCase, max(abs(a.map - e.M2d(:))), 1e-3);
verifyGreaterThan(testCase, max(abs(b.map - e.M1(:))), 1e-3);
fprintf('TEST fixture, source: max |diff| U1 %.3g, U3 %.3g, M1 %.3g, M2d %.3g\n', max(abs(a.U1 - e.U1(:))), ...
    max(abs(a.companion - e.U3(:))), max(abs(a.map - e.M1(:))), max(abs(b.map - e.M2d(:))));
verifyError(testCase, @() rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'meg', 'Method', 'M2'), ...
    'rsa_meeg:defaults:FullNormalisationInSource');
if ~any(strcmp(rsa_meeg.defaults().eeg_experiment_a_outcome, {'M1','M2d'}))
    verifyError(testCase, @() rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'eeg'), ...
        'rsa_meeg:defaults:EEGMethodRequired');
end
verifyError(testCase, @() rsa_meeg.source_searchlight(Y(:, 1, :), nb, model, 'Modality', 'meg'), 'rsa_meeg:source:Data');
end

function test_explicit_m2e_source_searchlight(testCase)
% An explicit 'M2e' (crossnobis without normalisation) runs for MEG and EEG. Check of the M2e path: rescaling every
% source to unit residual variance makes M2e of the rescaled data equal M2d of the original data.
[Y, model, nb] = source_data(testCase.TestData.fx);
[V, R, C] = size(Y);
for mod = {'meg','eeg'}
    e = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', mod{1}, 'Method', 'M2e', 'Companion', false);
    verifyEqual(testCase, e.method, 'M2e');
    verifyEqual(testCase, e.method_name, 'crossnobis without normalisation');
    verifyEqual(testCase, size(e.map), [V 1]);
    verifyTrue(testCase, all(isfinite(e.map)));
end
E = Y - mean(Y, 2);
rvar = sum(sum(E.^2, 2), 3) / (R * C);
d = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'eeg', 'Method', 'M2d', 'Companion', false);
u = rsa_meeg.source_searchlight(Y ./ sqrt(rvar), nb, model, 'Modality', 'eeg', 'Method', 'M2e', 'Companion', false);
verifyEqual(testCase, u.map, d.map, 'AbsTol', 1e-9);
end

function test_shipped_eeg_default_end_to_end(testCase)
% Pins the released Experiment A decision and runs an EEG source searchlight without 'Method' under it.
d = rsa_meeg.defaults;
verifyEqual(testCase, d.eeg_experiment_a_outcome, 'M2d', ['pins the released Experiment A decision ' ...
    '(EEG source-space default M2d); decision files predictions.json md5 4472132448c1de0f280638a08daf48ff ' ...
    'and addendum1_eval.json md5 0b6fe1dc0b05d5cb3540145185b5f2c7']);
[Y, model, nb] = source_data(testCase.TestData.fx);
a = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'eeg');
b = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'eeg', 'Method', 'M2d');
c = rsa_meeg.source_searchlight(Y, nb, model, 'Modality', 'eeg', 'Method', 'M1');
verifyEqual(testCase, a.method, 'M2d');
verifyEqual(testCase, a.map, b.map);
verifyEqual(testCase, a.companion, b.companion);
verifyEqual(testCase, a.map, testCase.TestData.fx.source.expected.M2d(:), 'AbsTol', 1e-5);
verifyEqual(testCase, c.method, 'M1');
verifyGreaterThan(testCase, max(abs(a.map - c.map)), 1e-3);
end

function test_sensor_rdms_match_python(testCase)
[X, mask, wins] = sensor_data(testCase.TestData.fx);
e = testCase.TestData.fx.sensor.expected;
out = rsa_meeg.sensor_rdms(X, mask, wins);
verifyEqual(testCase, out.normalisation, 'full');
verifyEqual(testCase, size(out.crossnobis), size(e.crossnobis));
rel = max(abs(out.crossnobis(:) - e.crossnobis(:))) / max(abs(e.crossnobis(:)));
verifyLessThan(testCase, rel, 1e-5);
verifyEqual(testCase, out.correlation, e.correlation, 'AbsTol', 1e-9);
verifyEqual(testCase, out.lw_shrinkage, e.lw_shrinkage, 'AbsTol', 1e-9);
% a wrong mask changes the crossnobis RDM by far more than the tolerance
mask2 = mask; mask2(1, 1) = false;
out2 = rsa_meeg.sensor_rdms(X, mask2, wins);
verifyGreaterThan(testCase, max(abs(out2.crossnobis(:) - e.crossnobis(:))) / max(abs(e.crossnobis(:))), 1e-3);
fprintf('TEST fixture, sensor: crossnobis max |diff| / max |D| %.3g, correlation max |diff| %.3g, shrinkage diff %.3g\n', ...
    rel, max(abs(out.correlation(:) - e.correlation(:))), abs(out.lw_shrinkage - e.lw_shrinkage));
verifyError(testCase, @() rsa_meeg.sensor_rdms(X, mask, wins, 'Normalisation', 'diagonal'), ...
    'rsa_meeg:sensor:Normalisation');
verifyError(testCase, @() rsa_meeg.sensor_rdms(X, mask(:, 1:2), wins), 'rsa_meeg:sensor:Mask');
end

% ------------------------------------------------------------------------------------------------- inference
function test_signflip_reproduces_the_paper_n14_result(testCase)
% Exact sign-flip test at N = 14 (2^14 sign patterns), compared with the paper's group result copied into the
% fixture python/tests/fixtures/paper_n14_h1_signflip.json (H1, crossnobis, gradiometers).
fx = jsondecode(fileread(fullfile(testCase.TestData.root, 'python', 'tests', 'fixtures', 'paper_n14_h1_signflip.json')));
verifyEqual(testCase, fx.n, 14);
r = rsa_meeg.signflip_test(fx.per_subject);
verifyEqual(testCase, r.kind, 'exhaustive');
verifyEqual(testCase, r.n_signs, fx.n_signs);
verifyEqual(testCase, r.p_one_sided, fx.p_one_sided);
verifyEqual(testCase, r.mean, fx.mean, 'AbsTol', 1e-15);
verifyError(testCase, @() rsa_meeg.signflip_test(fx.per_subject, 'MaxExhaustive', 13), ...
    'rsa_meeg:inference:TooManyParticipants');
end

function test_signflip_known_answers_and_limits(testCase)
r = rsa_meeg.signflip_test([0.3 0.1 0.2 0.5 0.4]);
verifyEqual(testCase, r.p_one_sided, 1 / 32);
verifyEqual(testCase, r.n_signs, 32);
r = rsa_meeg.signflip_test(-[0.3 0.1 0.2 0.5 0.4]);
verifyEqual(testCase, r.p_one_sided, 1);
r = rsa_meeg.signflip_test(gen_values(16, 7, struct('p', 1000003, 'a', 7919, 'b', 104729, 'c', 1299709, 'd', 12345)));
verifyEqual(testCase, r.n_signs, 2^16);                                   % default MaxExhaustive = 16
verifyError(testCase, @() rsa_meeg.signflip_test(ones(17, 1)), 'rsa_meeg:inference:TooManyParticipants');
verifyError(testCase, @() rsa_meeg.signflip_test([1 NaN]), 'rsa_meeg:inference:Values');
verifyError(testCase, @() rsa_meeg.signflip_test([1 2], 'MaxExhaustive', 0), 'rsa_meeg:inference:MaxExhaustive');
end

% ------------------------------------------------------------------------------------------------- TEST data
function x = gen_values(n, offset, g)
% Integer cubic congruential generator of python/tests/v03_fixture.py (exact in double precision).
s = (offset:offset + n - 1).';
assert(s(end) < g.p);
t = mod(s .* s, g.p);
u = mod(t .* s, g.p);
v = mod(g.a * u + g.b * t + g.c * s + g.d, g.p);
x = v / g.p - 0.5;
end

function [Y, model, nb] = source_data(fx)
g = fx.generator; s = fx.source;
V = s.V; R = s.R; C = s.C; K = s.K;
noise = permute(reshape(gen_values(V * R * C, s.off_noise, g), [C R V]), [3 2 1]);   % Y(v, r, c), row-major order
f = reshape(gen_values(C * K, s.off_feat, g), [K C]).';
A = reshape(gen_values(V * K, s.off_mix, g), [K V]).';
gain = repmat(s.gain_out, V, 1);
gain(s.patch(1) + 1:s.patch(2)) = s.gain_in;
Y = noise + reshape(gain .* (A * f.'), [V 1 C]);
[J, I] = find(triu(true(C), 1).');
model = sqrt(sum((f(I, :) - f(J, :)).^2, 2));
raw = s.neighbourhoods_1based;
if iscell(raw)
    nb = cellfun(@(x) x(:), raw, 'UniformOutput', false);
else
    nb = num2cell(raw, 2);
    nb = cellfun(@(x) x(:), nb, 'UniformOutput', false);
end
nb = nb(:);
end

function [X, mask, wins] = sensor_data(fx)
g = fx.generator; e = fx.sensor;
C = e.C; R = e.R; F = e.F; T = e.T;
X = permute(reshape(gen_values(C * R * F * T, e.off_noise, g), [T F R C]), [4 3 2 1]);   % X(c, r, f, t)
P = reshape(gen_values(C * F, e.off_pat, g), [F C]).';
X = X + e.gain * reshape(P, [C 1 F 1]);
mask = true(C, R);
for k = 1:size(e.masked, 1)
    mask(e.masked(k, 1) + 1, e.masked(k, 2) + 1) = false;
end
wins = [e.windows(:, 1) + 1, e.windows(:, 2)];
end
