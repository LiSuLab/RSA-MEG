function [stems, p1, p2] = mv4_grad_pairs(ch)
% MV4_GRAD_PAIRS  Neuromag planar gradiometer pairs from channel names: same stem, last digit 2 and 3
% (e.g. MEG0112 / MEG0113). Returns the site stems in order of first appearance and the two indices.
ch = cellstr(ch(:));
st = cellfun(@(s) s(1:end-1), ch, 'UniformOutput', false);
[stems, ~, ic] = unique(st, 'stable');
p1 = zeros(numel(stems), 1); p2 = p1;
for k = 1:numel(stems)
    i = find(ic == k);
    assert(numel(i) == 2, 'site %s does not have exactly 2 gradiometers', stems{k});
    d = cellfun(@(s) s(end), ch(i));
    assert(all(sort(d(:))' == '23'), 'site %s: unexpected gradiometer suffixes %s', stems{k}, d);
    p1(k) = i(d == '2');
    p2(k) = i(d == '3');
end
end
