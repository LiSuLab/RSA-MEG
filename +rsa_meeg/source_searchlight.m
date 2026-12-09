function out = source_searchlight(Y, neighbourhoods, model_rdm, varargin)
%SOURCE_SEARCHLIGHT Source-space searchlight RSA with the RSA-MEEG 0.3 defaults.
%   out = rsa_meeg.source_searchlight(Y, neighbourhoods, model_rdm, 'Modality', 'meg')
%   out = rsa_meeg.source_searchlight(..., 'Modality', 'eeg', 'Method', 'M1')   % or 'M2d', 'M2e'
%
%   Y               single-trial source estimates, n_sources x n_repetitions x n_conditions (one trial per
%                   condition and repetition; at least 2 repetitions and 3 conditions).
%   neighbourhoods  n_sources x 1 cell; cell v holds the source indices of the searchlight centred on source v
%                   (including v), e.g. all sources within 20 mm geodesic distance.
%   model_rdm       model RDM vector in pdist order (upper triangle, row-major), n_conditions*(n_conditions-1)/2.
%
%   Name-value options:
%     'Modality'  'meg' or 'eeg' (required).
%     'Method'    [] (modality default), 'M1' (correlation RSA), 'M2d' (crossnobis with diagonal
%                 normalisation) or 'M2e' (crossnobis without normalisation). MEG default: 'M1'.
%                 EEG: rsa_meeg.defaults().eeg_experiment_a_outcome; when it is 'M1' or 'M2d' that method is
%                 the default, and for the other values an EEG call without
%                 'Method' raises rsa_meeg:defaults:EEGMethodRequired. 'M2' (full normalisation) raises
%                 rsa_meeg:defaults:FullNormalisationInSource.
%     'Companion' true (default): also return the neighbourhood ANOVA map (U3).
%
%   out.map is the Spearman correlation between each searchlight RDM and the model RDM (model ranks with ties
%   averaged); out.companion is U3, the mean over each neighbourhood of the cross-validated ANOVA map (U1, also
%   returned). The computations follow the v3 Python functions (rsa_meeg.v3core.simlib.methods);
%   tests/test_v03_defaults.m checks them against the Python output.
p = inputParser;
addParameter(p, 'Modality', '');
addParameter(p, 'Method', []);
addParameter(p, 'Companion', true);
parse(p, varargin{:}); o = p.Results;
if isempty(o.Modality)
    error('rsa_meeg:source:Modality', 'Give ''Modality'', ''meg'' or ''eeg''.');
end
method = rsa_meeg.source_method(o.Modality, o.Method);
d = rsa_meeg.defaults;
if ~isnumeric(Y) || ~isreal(Y) || ndims(Y) ~= 3 || any(~isfinite(Y(:)))
    error('rsa_meeg:source:Data', 'Y must be a finite real n_sources x n_repetitions x n_conditions array.');
end
Y = double(Y);
[V, R, C] = size(Y);
if R < 2 || C < 3
    error('rsa_meeg:source:Data', 'Y needs at least 2 repetitions and 3 conditions.');
end
if ~iscell(neighbourhoods) || numel(neighbourhoods) ~= V
    error('rsa_meeg:source:Neighbourhoods', 'neighbourhoods must be a cell with one index vector per source.');
end
for v = 1:V
    nb = neighbourhoods{v};
    if isempty(nb) || ~isnumeric(nb) || any(nb < 1 | nb > V | nb ~= floor(nb)) || numel(unique(nb)) ~= numel(nb)
        error('rsa_meeg:source:Neighbourhoods', 'Neighbourhood %d must hold unique source indices 1..%d.', v, V);
    end
end
[I, J] = upper_pairs(C);
P = numel(I);
model_rdm = double(model_rdm(:));
if numel(model_rdm) ~= P || any(~isfinite(model_rdm))
    error('rsa_meeg:source:Model', 'model_rdm must hold %d finite values for %d conditions.', P, C);
end
mr = centred_ranks(model_rdm);
% univariate: cross-validated ANOVA map (U1)
Ym = mean(Y, 2);                                   % V x 1 x C
E = Y - Ym;
sw2 = sum(sum(E.^2, 2), 3) / (C * (R - 1));
m = Y - mean(Y, 3);
S = sum(m, 2);
cross = (sum(S.^2, 3) - sum(sum(m.^2, 2), 3)) / (R * (R - 1)) / (C - 1);
U1 = cross ./ sw2;
Ym = reshape(Ym, V, C);
rho = zeros(V, 1);
switch method
    case 'M1'
        lin = sub2ind([C C], I, J);
        for v = 1:V
            Pm = Ym(neighbourhoods{v}, :);
            Pm = Pm - mean(Pm, 1);
            Pm = Pm ./ (sqrt(sum(Pm.^2, 1)) + 1e-20);
            G = Pm' * Pm;
            rho(v) = spearman_centred(1 - G(lin), mr);
        end
    case {'M2d', 'M2e'}
        Ssum = reshape(sum(Y, 2), V, C);
        dS = Ssum(:, I) - Ssum(:, J);
        acc = dS.^2;
        for r = 1:R
            Yr = reshape(Y(:, r, :), V, C);
            dr = Yr(:, I) - Yr(:, J);
            acc = acc - dr.^2;
        end
        Dv = acc / (R * (R - 1));                  % per-source cross-validated pair distances
        rvar = sum(sum(E.^2, 2), 3) / (R * C);     % per-source residual variance
        if strcmp(method, 'M2d')
            W = Dv ./ max(rvar, 1e-300);
        else
            W = Dv;                                % M2e: no normalisation
        end
        for v = 1:V
            rho(v) = spearman_centred(sum(W(neighbourhoods{v}, :), 1).', mr);
        end
end
out = struct();
out.modality = lower(char(string(o.Modality)));
out.method = method;
out.method_name = d.method_names.(method);
out.map = rho;
out.U1 = U1;
if o.Companion
    U3 = zeros(V, 1);
    for v = 1:V
        U3(v) = mean(U1(neighbourhoods{v}));
    end
    cm = d.source_companion_map.(out.modality);
    out.companion = U3;
    out.companion_name = sprintf('%s (%s)', d.method_names.(cm), cm);
end
end

function [I, J] = upper_pairs(C)
[J, I] = find(triu(true(C), 1).');                 % row-major upper triangle (pdist order)
end

function m = centred_ranks(x)
n = numel(x);
[s, ord] = sort(x);
r = zeros(n, 1);
i = 1;
while i <= n
    j = i;
    while j < n && s(j + 1) == s(i)
        j = j + 1;
    end
    r(ord(i:j)) = (i + j) / 2;
    i = j + 1;
end
r = r - mean(r);
m = r / norm(r);
end

function rho = spearman_centred(d, mr)
% rho = sum_k k * mr(order_k) / sqrt(P (P^2 - 1) / 12), order = stable ascending sort of d (as in v3)
P = numel(d);
[~, ord] = sort(d(:));
rho = ((0:P-1) * mr(ord)) / sqrt(P * (P^2 - 1) / 12);
end
