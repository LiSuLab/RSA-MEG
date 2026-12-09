function rows = defaults_table(outcome)
%DEFAULTS_TABLE Table of recommended settings, built from rsa_meeg.defaults.
%   rows = rsa_meeg.defaults_table returns a 5 x 1 struct array with fields setting, MEG, EEG, python, matlab
%   (struct2table(rows) gives a MATLAB table). rows = rsa_meeg.defaults_table(outcome) shows the table for an
%   Experiment A outcome ('pending', 'M1', 'M2d', 'undetermined', 'tie'). The rows equal the Python
%   rsa_meeg.defaults.as_table() (docs/defaults_table.json is generated from it; tests/test_v03_defaults.m
%   checks the two agree).
d = rsa_meeg.defaults;
if nargin < 1 || isempty(outcome), outcome = d.eeg_experiment_a_outcome; end
outcome = char(string(outcome));
if ~any(strcmp(outcome, d.eeg_outcomes))
    error('rsa_meeg:defaults:Outcome', 'The EEG outcome must be one of pending, M1, M2d, undetermined, tie.');
end
lab = @(code) sprintf('%s (%s)', d.method_names.(code), code);
if any(strcmp(outcome, {'M1','M2d'}))
    eeg = lab(outcome);
else
    eeg = sprintf('explicit choice: %s or %s (EEG default status: %s)', lab('M1'), lab('M2d'), outcome);
end
norm = d.source_crossnobis_normalisation;
sensor = sprintf('%s with %s normalisation; %s distance reported alongside', d.sensor_roi_distance, ...
    d.sensor_roi_normalisation, strjoin(d.sensor_roi_also_report, ', '));
rows = struct('setting', {}, 'MEG', {}, 'EEG', {}, 'python', {}, 'matlab', {});
rows(1).setting = 'Source-space searchlight RSA';
rows(1).MEG = lab(d.meg_source_searchlight_method);
rows(1).EEG = eeg;
rows(1).python = 'rsa_meeg.source.searchlight_rsa(Y, sl, model_rdm, modality=..., method=None)';
rows(1).matlab = 'rsa_meeg.source_searchlight(Y, neighbourhoods, model_rdm, ''Modality'', ...)';
rows(2).setting = 'Model-free companion map';
rows(2).MEG = lab(d.source_companion_map.meg);
rows(2).EEG = lab(d.source_companion_map.eeg);
rows(2).python = 'returned by searchlight_rsa() as ''companion'' (companion=True)';
rows(2).matlab = 'returned by rsa_meeg.source_searchlight as out.companion';
rows(3).setting = 'Crossnobis normalisation in source-space searchlights';
rows(3).MEG = sprintf('%s (M2d)', norm);
rows(3).EEG = sprintf('%s (M2d)', norm);
rows(3).python = 'method=''M2d''; method=''M2e'' gives crossnobis without normalisation; method=''M2'' raises ValueError';
rows(3).matlab = ['''Method'',''M2d''; ''Method'',''M2e'' gives crossnobis without normalisation; ' ...
    '''Method'',''M2'' raises rsa_meeg:defaults:FullNormalisationInSource'];
rows(4).setting = 'Sensor and ROI tests';
rows(4).MEG = sensor;
rows(4).EEG = sensor;
rows(4).python = 'rsa_meeg.sensor.sensor_rdms(X, mask, windows) returns both RDM sets';
rows(4).matlab = 'rsa_meeg.sensor_rdms(X, mask, windows) returns both RDM sets';
rows(5).setting = 'MEG+EEG joint readout and fusion';
rows(5).MEG = 'experimental';
rows(5).EEG = 'experimental';
rows(5).python = 'rsa_meeg.experimental (ExperimentalWarning)';
rows(5).matlab = 'rsa_meeg.experimental_distance_sum_fusion (warning rsa_meeg:experimental)';
rows = rows(:);
end
