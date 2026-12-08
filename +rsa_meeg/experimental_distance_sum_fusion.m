function fused = experimental_distance_sum_fusion(raw_rdms, n_features)
%EXPERIMENTAL_DISTANCE_SUM_FUSION EXPERIMENTAL MEG+EEG distance-sum fusion of crossnobis RDMs.
%   fused = rsa_meeg.experimental_distance_sum_fusion({raw_meg, raw_eeg}, [n_meg, n_eeg])
%
%   EXPERIMENTAL in RSA-MEEG 0.3: the interface can change in a later release, and every call issues the warning
%   rsa_meeg:experimental. raw_rdms holds crossnobis RDMs of each modality computed on its own whitened data
%   without per-feature normalisation (equal sizes); n_features holds each modality's feature count per window
%   (channels x samples). fused = sum of the raw RDMs / sum(n_features). With the same retained epochs in all
%   modalities this equals crossnobis on the stacked block-whitened data. Same definition as the Python
%   rsa_meeg.experimental.distance_sum_fusion.
warning('rsa_meeg:experimental', 'rsa_meeg.experimental_distance_sum_fusion is experimental in RSA-MEEG 0.3.');
if ~iscell(raw_rdms) || numel(raw_rdms) < 2 || numel(raw_rdms) ~= numel(n_features)
    error('rsa_meeg:experimental:Inputs', 'Give at least two RDM arrays and one feature count per array.');
end
if any(n_features(:) <= 0)
    error('rsa_meeg:experimental:Inputs', 'Feature counts must be positive.');
end
fused = zeros(size(raw_rdms{1}));
for k = 1:numel(raw_rdms)
    if ~isequal(size(raw_rdms{k}), size(fused))
        error('rsa_meeg:experimental:Inputs', 'The RDM arrays must have the same size.');
    end
    fused = fused + double(raw_rdms{k});
end
fused = fused / sum(n_features(:));
end
