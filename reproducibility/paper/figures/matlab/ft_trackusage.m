function ft_trackusage(varargin)
% FT_TRACKUSAGE  No-op shim (matlab_v4 figure library, 2026-12-08).
% FieldTrip's own ft_trackusage (utilities/ft_trackusage.m) writes
% prefdir/fieldtripprefs.mat and, unless disabled, sends usage events to an
% external web service. This project must not contact outside services or
% write outside its folders, so this shim is placed FIRST on the MATLAB path
% by mv4_setup.m and shadows the FieldTrip function. It does nothing.
end
