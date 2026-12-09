function out = signflip_test(x, varargin)
%SIGNFLIP_TEST One-sided (greater) exact sign-flip test of the group mean.
%   out = rsa_meeg.signflip_test(x) tests whether the mean of x (one value per participant) is greater than zero
%   by enumerating all 2^N sign patterns (N = numel(x)); the first pattern is the observed one. The p-value is the
%   fraction of patterns whose mean is at least the observed mean (tolerance 1e-12 * max(1, |observed mean|)),
%   the statistic and rule of the Python rsa_meeg.inference.signflip_test.
%
%   out = rsa_meeg.signflip_test(x, 'MaxExhaustive', m) sets the largest N for which the test runs (default 16).
%   Larger N raise rsa_meeg:inference:TooManyParticipants; time and memory grow with 2^N.
%
%   Fields: mean, p_one_sided, n, n_signs, kind ('exhaustive'), min_p. tests/test_v03_defaults.m checks the
%   function against a group result of the paper with 14 participants.
p = inputParser;
addParameter(p, 'MaxExhaustive', 16);
parse(p, varargin{:});
m = p.Results.MaxExhaustive;
if ~isnumeric(m) || ~isscalar(m) || ~isreal(m) || ~isfinite(m) || m < 1 || m ~= floor(m)
    error('rsa_meeg:inference:MaxExhaustive', 'MaxExhaustive must be a positive integer.');
end
if ~isnumeric(x) || ~isreal(x) || isempty(x) || any(~isfinite(x(:)))
    error('rsa_meeg:inference:Values', 'x must be a non-empty finite real vector, one value per participant.');
end
x = double(x(:));
n = numel(x);
if n > m
    error('rsa_meeg:inference:TooManyParticipants', ...
        'The exhaustive sign-flip test supports N <= MaxExhaustive = %d participants (got N = %d).', m, n);
end
k = (0:2^n - 1).';
S = 1 - 2 * mod(floor(k ./ 2.^(0:n - 1)), 2);   % 2^n x n; row 1 = all +1 (observed), same order as Python
null = S * x / n;
obs = null(1);
pval = mean(null >= obs - 1e-12 * max(1, abs(obs)));
out = struct('mean', obs, 'p_one_sided', pval, 'n', n, 'n_signs', 2^n, 'kind', 'exhaustive', 'min_p', 1 / 2^n);
end
