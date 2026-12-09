function h = mv4_md5(f)
% MV4_MD5  md5 of a file (macOS md5 -q).
[st, out] = system(sprintf('md5 -q "%s"', f));
assert(st == 0, 'md5 failed for %s', f);
h = strtrim(out);
end
