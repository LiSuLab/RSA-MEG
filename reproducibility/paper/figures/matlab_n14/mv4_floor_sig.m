function y = mv4_floor_sig(v, sig)
% MV4_FLOOR_SIG  Truncate |v| to sig significant digits (colour-bar end ticks inside the limits; as figlib).
if nargin < 2, sig = 2; end
if v == 0, y = 0; return; end
d = 10 ^ (floor(log10(abs(v))) - (sig - 1));
y = sign(v) * floor(abs(v) / d) * d;
end
