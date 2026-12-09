function P = v4_paths()
% V4_PATHS  matlab_v4 paths plus the v4 package locations (no side effects).
P = mv4_paths();
P.F = fullfile(P.V, 'figures', 'v4');
P.maps = fullfile(P.F, 'maps_m14');
P.code_maps = fullfile(P.F, 'code_maps');
P.w4 = fullfile(P.work, 'v4');            % export_inputs_v4.py output
end
