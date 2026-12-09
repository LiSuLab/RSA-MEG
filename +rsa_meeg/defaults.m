function d = defaults
%DEFAULTS Recommended analysis settings of RSA-MEEG 0.3.0 (the toolbox defaults).
%   d = rsa_meeg.defaults returns a struct. rsa_meeg.source_searchlight and rsa_meeg.sensor_rdms read it, and
%   rsa_meeg.defaults_table turns it into the table of recommended settings.
%
%   Method names (fixed): cross-validated ANOVA map (U1), neighbourhood ANOVA map (U3), encoding model (U2),
%   correlation RSA (M1), crossnobis with diagonal normalisation (M2d), crossnobis without normalisation (M2e),
%   crossnobis with full normalisation (M2).
%
%   d.eeg_experiment_a_outcome sets the EEG source-space searchlight method, from the EEG readout of
%   Experiment A of the RSA-MEEG benchmark. In 0.3.0 it is 'M2d': EEG source-space searchlights use crossnobis
%   with diagonal normalisation by default, and correlation RSA stays available with 'Method','M1'.
%   Accepted values:
%     'M1' or 'M2d'                     that method is the EEG default
%     'pending', 'undetermined', 'tie'  EEG searchlights name their method in each call
%   For 'pending', 'undetermined' and 'tie', an EEG source-space searchlight takes an explicit 'Method'
%   ('M1' or 'M2d') and raises rsa_meeg:defaults:EEGMethodRequired without one.
%   The Python constant rsa_meeg.defaults.EEG_EXPERIMENT_A_OUTCOME holds the same value.
d = struct();
d.version = rsa_meeg.version;
% ---------------------------------------------------------------------------------------------------------------
% The EEG source-space searchlight default: one constant, set from Experiment A of the RSA-MEEG benchmark.
d.eeg_experiment_a_outcome = 'M2d';
% ---------------------------------------------------------------------------------------------------------------
d.eeg_outcomes = {'pending','M1','M2d','undetermined','tie'};
d.method_names = struct('U1','cross-validated ANOVA map','U2','encoding model','U3','neighbourhood ANOVA map', ...
    'M1','correlation RSA','M2d','crossnobis with diagonal normalisation','M2e','crossnobis without normalisation', ...
    'M2','crossnobis with full normalisation');
d.meg_source_searchlight_method = 'M1';
d.source_searchlight_methods = {'M1','M2d','M2e'};
d.source_companion_map = struct('meg','U3','eeg','U3');
d.source_crossnobis_normalisation = 'diagonal';
d.sensor_roi_distance = 'crossnobis';
d.sensor_roi_normalisation = 'full';
d.sensor_roi_also_report = {'correlation'};
d.experimental_helpers = {'rsa_meeg.experimental_distance_sum_fusion'};
end
