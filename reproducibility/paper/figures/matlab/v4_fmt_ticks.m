function c = v4_fmt_ticks(ticks)
% V4_FMT_TICKS  Tick labels (%g, typographic minus U+2212) as a cell array of char.
c = arrayfun(@mv4_fmt, ticks, 'UniformOutput', false);
end
