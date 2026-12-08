function out = sensor_rdms(X, mask, windows, varargin)
%SENSOR_RDMS Sensor and ROI RDMs with the RSA-MEEG 0.3 defaults.
%   out = rsa_meeg.sensor_rdms(X, mask, windows)
%
%   X        epochs, n_conditions x n_repetitions x n_channels x n_samples (missing epochs: any finite values,
%            excluded through mask).
%   mask     n_conditions x n_repetitions logical, true for a retained epoch.
%   windows  n_windows x 2 sample ranges [first last] (1-based, inclusive).
%
%   Default: crossnobis with full normalisation (data whitened with the symmetric inverse square root of the
%   Ledoit-Wolf shrunk residual covariance, pooled over retained epochs and samples; distances averaged over
%   ordered pairs of different repetitions in which both conditions are present, divided by the number of
%   features), with the correlation distance between condition-mean patterns reported alongside.
%   out.crossnobis and out.correlation are n_windows x n_pairs (pdist order); out.lw_shrinkage,
%   out.crossnobis_min_fold_pairs. The computations follow the v3 Python functions (rsa_meeg.v3core.real.rsa_core);
%   tests/test_v03_defaults.m checks them against the Python output.
p = inputParser;
addParameter(p, 'Normalisation', rsa_meeg.defaults().sensor_roi_normalisation);
addParameter(p, 'AlsoCorrelation', true);
parse(p, varargin{:}); o = p.Results;
if ~strcmp(char(string(o.Normalisation)), 'full')
    error('rsa_meeg:sensor:Normalisation', 'Sensor and ROI crossnobis uses full normalisation (''full'').');
end
if ~isnumeric(X) || ~isreal(X) || ndims(X) > 4 || any(~isfinite(X(:)))
    error('rsa_meeg:sensor:Data', 'X must be a finite real n_conditions x n_repetitions x n_channels x n_samples array.');
end
X = double(X);
[C, R, F, T] = size(X);
if C < 3 || R < 2
    error('rsa_meeg:sensor:Data', 'X needs at least 3 conditions and 2 repetitions.');
end
mask = logical(mask);
if ~isequal(size(mask), [C, R])
    error('rsa_meeg:sensor:Mask', 'mask must be n_conditions x n_repetitions.');
end
if ~isnumeric(windows) || size(windows, 2) ~= 2 || isempty(windows) || any(windows(:) < 1 | windows(:) > T) ...
        || any(windows(:, 2) < windows(:, 1)) || any(windows(:) ~= floor(windows(:)))
    error('rsa_meeg:sensor:Windows', 'windows must be n x 2 [first last] sample indices within 1..%d.', T);
end
% residual covariance (Ledoit-Wolf) and whitening
nc = sum(mask, 2);
mk = double(mask);
cmean = reshape(sum(mk .* X, 2), C, F, T) ./ max(nc, 1);          % C x F x T
keep = mask & (nc >= 2);
Z = zeros(nnz(keep) * T, F);                                        % residual vectors (epochs x samples) x F
row = 0;
for c = 1:C
    for r = 1:R
        if keep(c, r)
            res = reshape(X(c, r, :, :), F, T) - reshape(cmean(c, :, :), F, T);
            Z(row + (1:T), :) = res.';
            row = row + T;
        end
    end
end
[Sig, shrink] = ledoit_wolf(Z);
[U, w] = eig((Sig + Sig.') / 2, 'vector');
w = max(w, max(w) * 1e-12);
Wm = (U ./ sqrt(w).') * U.';
Xw = zeros(size(X));
for c = 1:C
    for r = 1:R
        Xw(c, r, :, :) = reshape(Wm * reshape(X(c, r, :, :), F, T), [1 1 F T]);
    end
end
[J, I] = find(triu(true(C), 1).');                                   % row-major pairs (I < J), pdist order
lin = sub2ind([C C], I, J);
nw = size(windows, 1);
cn = zeros(nw, numel(I));
nmin = inf;
M = double(mask.');                                                   % R x C
for k = 1:nw
    idx = windows(k, 1):windows(k, 2);
    nf = F * numel(idx);
    Pt = reshape(Xw(:, :, :, idx), C, R, nf);                          % C x R x nf
    num = zeros(C); den = zeros(C);
    for a = 1:R
        for b = 1:R
            if a == b, continue; end
            xa = reshape(Pt(:, a, :), C, nf); xb = reshape(Pt(:, b, :), C, nf);
            G = xa * xb.';                                            % G(i,j) = <x_ia, x_jb>
            q = M(a, :) .* M(b, :);                                   % both folds hold the condition
            dg = diag(G).';
            t1 = (q .* dg).' * q;
            t3 = (q.' * q) .* G;
            num = num + t1 + t1.' - t3 - t3.';
            den = den + q.' * q;
        end
    end
    if any(den(lin) <= 0)
        error('rsa_meeg:sensor:FoldPairs', 'A condition pair has no ordered pair of repetitions with both conditions present.');
    end
    D = num ./ den;
    cn(k, :) = D(lin).' / nf;
    nmin = min(nmin, min(den(lin)));
end
out = struct('crossnobis', cn, 'crossnobis_min_fold_pairs', nmin, 'lw_shrinkage', shrink, 'normalisation', 'full');
if o.AlsoCorrelation
    co = zeros(nw, numel(I));
    for k = 1:nw
        idx = windows(k, 1):windows(k, 2);
        Yc = reshape(cmean(:, :, idx), C, []);
        Yc = Yc - mean(Yc, 2);
        Yc = Yc ./ (sqrt(sum(Yc.^2, 2)) + 1e-30);
        G = Yc * Yc.';
        co(k, :) = 1 - G(lin).';
    end
    out.correlation = co;
end
end

function [Sig, shrink] = ledoit_wolf(Z)
% Ledoit-Wolf shrunk covariance of centred rows of Z (same estimator as rsa_core.ledoit_wolf).
[n, p] = size(Z);
S = (Z.' * Z) / n;
mu = trace(S) / p;
d2 = sum((S - mu * eye(p)).^2, 'all') / p;
z2 = sum(Z.^2, 2);
b2 = (sum(z2.^2) / n - sum(S.^2, 'all')) / (n * p);
b2 = min(b2, d2);
if d2 == 0, shrink = 0; else, shrink = b2 / d2; end
Sig = (1 - shrink) * S + shrink * mu * eye(p);
end
