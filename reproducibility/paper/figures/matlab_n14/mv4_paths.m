function P = mv4_paths()
% MV4_PATHS  Project paths (no side effects).
P.root  = getenv('RSA_MEEG_ROOT');
P.V     = fullfile(P.root, 'revision_20261204_v3');
P.mv4   = fullfile(P.V, 'figures', 'matlab_v4');
P.code  = fullfile(P.mv4, 'code_m14');
P.out   = fullfile(P.mv4, 'out_m14');
P.work  = fullfile(P.mv4, 'work_m14');
P.logs  = fullfile(P.mv4, 'logs_m14');
P.ft    = fullfile(P.V, 'tools', 'fieldtrip-20251218');
P.fsurf = fullfile(P.root, 'subjects', 'fsaverage', 'surf');
P.flabel = fullfile(P.root, 'subjects', 'fsaverage', 'label');
P.src   = fullfile(P.root, 'analysis', 'corrected_MEG_anatomical_geometry_v1', 'fsaverage-ico4-src.fif');
end
