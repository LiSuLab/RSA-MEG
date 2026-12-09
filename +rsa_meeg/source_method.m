function method = source_method(modality, method, outcome)
%SOURCE_METHOD Method of a source-space searchlight: the explicit method, else the modality default.
%   method = rsa_meeg.source_method(modality)            % modality default ('meg' or 'eeg')
%   method = rsa_meeg.source_method(modality, method)    % explicit 'M1', 'M2d' or 'M2e' ('' or [] = default)
%   method = rsa_meeg.source_method(modality, method, outcome)   % default for an Experiment A outcome
%   Errors: rsa_meeg:defaults:EEGMethodRequired (EEG without a method, outcome other than 'M1'/'M2d'),
%   rsa_meeg:defaults:FullNormalisationInSource ('M2'), rsa_meeg:defaults:Method, rsa_meeg:defaults:Modality,
%   rsa_meeg:defaults:Outcome.
d = rsa_meeg.defaults;
if nargin < 2, method = []; end
if nargin < 3 || isempty(outcome), outcome = d.eeg_experiment_a_outcome; end
modality = lower(char(string(modality)));
if ~any(strcmp(modality, {'meg','eeg'}))
    error('rsa_meeg:defaults:Modality', 'Modality must be ''meg'' or ''eeg''.');
end
outcome = char(string(outcome));
if ~any(strcmp(outcome, d.eeg_outcomes))
    error('rsa_meeg:defaults:Outcome', 'The EEG outcome must be one of pending, M1, M2d, undetermined, tie.');
end
if ~isempty(method)
    method = char(string(method));
    if any(strcmp(method, {'M2','full'}))
        error('rsa_meeg:defaults:FullNormalisationInSource', ['Source-space searchlights use crossnobis with ' ...
            'diagonal normalisation (''M2d''). Crossnobis with full normalisation is the sensor and ROI default: ' ...
            'rsa_meeg.sensor_rdms.']);
    end
    if ~any(strcmp(method, d.source_searchlight_methods))
        error('rsa_meeg:defaults:Method', ['Method must be ''M1'' (correlation RSA), ''M2d'' (crossnobis with diagonal ' ...
            'normalisation) or ''M2e'' (crossnobis without normalisation).']);
    end
    return
end
if strcmp(modality, 'meg')
    method = d.meg_source_searchlight_method;
elseif any(strcmp(outcome, {'M1','M2d'}))
    method = outcome;
else
    error('rsa_meeg:defaults:EEGMethodRequired', ['EEG source-space searchlights take an explicit method in ' ...
        'RSA-MEEG %s (EEG default status: ''%s''). Call with ''Method'',''M1'' (correlation RSA) or ' ...
        '''Method'',''M2d'' (crossnobis with diagonal normalisation).'], d.version, outcome);
end
end
