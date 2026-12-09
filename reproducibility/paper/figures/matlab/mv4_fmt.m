function s = mv4_fmt(v)
% MV4_FMT  Number as text with a typographic minus (U+2212), %g format.
s = sprintf('%g', v);
s = strrep(s, '-', char(8722));
end
