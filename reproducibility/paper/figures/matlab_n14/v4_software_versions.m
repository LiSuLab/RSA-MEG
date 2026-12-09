function v4_software_versions()
% V4_SOFTWARE_VERSIONS  Software versions of the matlab_v4 figure pipeline for the Methods (lead request, 2026-12-09):
% MATLAB (version, ver('MATLAB')), FieldTrip (ft_version on the folder MV4_SETUP puts on the path; that folder has
% no .git / .svn, so ft_version takes the version from the folder name and makes no system call), the MathWorks
% products the figure code needs (matlab.codetools.requiredFilesAndProducts on the v4 package scripts), the Python
% of the composer (mv4_compose.py: numpy, matplotlib, Pillow), date and host. Same path setup as the figure runs
% (MV4_SETUP: current folder = code, FieldTrip 20251218 via ft_defaults, maxNumCompThreads(2)).
% Writes $M/logs/software_versions.json only.
t0 = mv4_utc();
P = mv4_setup();
O = struct();
O.schema = 'mv4-software-versions-1';
O.writer = 'EXEC-FIG';
O.date_utc = t0;
[~, h] = system('hostname'); O.host = strtrim(h);
[~, osv] = system('sw_vers -productVersion'); O.os = struct('name', 'macOS', 'version', strtrim(osv), 'arch', computer('arch'));
% MATLAB
vm = ver('MATLAB');
O.matlab = struct('version', version, 'product', vm.Name, 'product_version', vm.Version, 'release', vm.Release, ...
    'date', vm.Date, 'root', matlabroot);
% FieldTrip
ftdir = fileparts(which('ft_defaults'));
assert(strcmp(ftdir, P.ft), 'FieldTrip on the path is not %s (%s)', P.ft, ftdir);
assert(~exist(fullfile(ftdir, '.git'), 'file') && ~exist(fullfile(ftdir, '.svn'), 'file'), 'FieldTrip folder is a repository');
[ftver, ftpath] = ft_version();
O.fieldtrip = struct('ft_version', ftver, 'path', ftpath, 'git_tag', 'none (release folder without .git)', ...
    'source', 'ft_version (version from the folder name fieldtrip-YYYYMMDD)', 'trackusage', 'disabled (ft_trackusage shim + ft_default.trackusage = ''no'')');
% MathWorks products needed by the figure code
scr = {'v4_fig1d', 'v4_fig2e', 'v4_fig3a', 'v4_fig4c', 'v4_figS2', 'v4_figS7', 'v4_figS9', 'v4_impulse'};
files = cellfun(@(s) fullfile(P.code, [s '.m']), scr, 'UniformOutput', false);
files = files(cellfun(@(f) exist(f, 'file') == 2, files));
[~, plist] = matlab.codetools.requiredFilesAndProducts(files);
O.required_products = arrayfun(@(p) struct('name', p.Name, 'version', p.Version, 'product_number', p.ProductNumber, ...
    'certain', p.Certain), plist, 'UniformOutput', false);
O.required_products_rule = 'matlab.codetools.requiredFilesAndProducts on the package scripts below (static analysis, FieldTrip included)';
O.scripts_analysed = cellfun(@(f) struct('file', f, 'md5', mv4_md5(f)), files, 'UniformOutput', false);
all_ = ver;
O.installed_products = arrayfun(@(p) struct('name', p.Name, 'version', p.Version, 'release', p.Release), all_, 'UniformOutput', false);
% Python of the composer
py = fullfile(P.root, 'venv', 'bin', 'python');
cmd = sprintf(['PYTHONDONTWRITEBYTECODE=1 nice -n 10 %s -I -B -c "import sys, json, numpy, matplotlib, PIL; ' ...
    'print(json.dumps({''python'': sys.version.split()[0], ''numpy'': numpy.__version__, ' ...
    '''matplotlib'': matplotlib.__version__, ''Pillow'': PIL.__version__}))"'], py);
[st, out] = system(cmd);
assert(st == 0, 'python version query failed: %s', out);
O.python_compose = jsondecode(strtrim(out));
O.python_compose.interpreter = py;
O.python_compose.use = 'mv4_compose.py (draw_spec): places the MATLAB rasters and vector items, writes the PDFs';
O.provenance = mv4_prov(fullfile(P.code, 'v4_software_versions.m'), {}, t0);
f = fullfile(P.logs, 'software_versions.json');
fid = fopen(f, 'w'); fwrite(fid, unicode2native(jsonencode(O, 'PrettyPrint', true), 'UTF-8')); fclose(fid);
fprintf('%s\n%s\n', f, mv4_md5(f));
end
