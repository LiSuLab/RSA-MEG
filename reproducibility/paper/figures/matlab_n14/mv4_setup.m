function P = mv4_setup()
% MV4_SETUP  Paths and constants for the matlab_v4 figure library.
%   Adds (in this order, first = highest precedence): this code folder
%   (contains the ft_trackusage no-op shim), FieldTrip 20251218 via
%   ft_defaults with online usage tracking disabled. Returns a struct with
%   the project paths. Read-only use of all inputs; writes only below
%   P.out / P.work / P.logs.
P = mv4_paths();
global ft_default
ft_default.trackusage = 'no';      % belt and braces: shim below already disables it
ft_default.checkpath  = 'once';
ft_default.showcallinfo = 'no';
ft_default.checkconfig = 'loose';
% MATLAB gives the CURRENT FOLDER precedence over the path, so the shim in
% P.code shadows FieldTrip's ft_trackusage even while ft_defaults prepends
% FieldTrip folders. Therefore always run with pwd == P.code.
assert(strcmp(pwd, P.code), 'run MATLAB with the current folder = %s (now %s)', P.code, pwd);
if ~contains(path, P.ft)
    addpath(P.ft);
    ft_defaults;
end
addpath(P.code, '-begin');         % shim + library take precedence
w = which('ft_trackusage');
assert(strcmp(w, fullfile(P.code, 'ft_trackusage.m')), 'ft_trackusage shim not first on path: %s', w);
maxNumCompThreads(2);
end
