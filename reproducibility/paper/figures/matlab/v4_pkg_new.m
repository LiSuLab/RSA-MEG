function spec = v4_pkg_new(pid, W, H)
% V4_PKG_NEW  Start a v4 map-panel package $F/maps/<pid>/ (schema 'mv4-panel-spec-1'; MAP_SPEC_V4 section 3).
% Rasters go to $F/maps/<pid>/rasters/<pid>__<name>.png and are referenced by paths relative to the package
% folder. Every package reserves a 4 x 4 mm top-left letter zone (FIG_RULINGS_S1 m14) that holds no item.
% Earlier rasters of this package (written by this script family only) are removed first.
P = v4_paths();
d = fullfile(P.maps, pid);
rd = fullfile(d, 'rasters');
if ~exist(rd, 'dir'), mkdir(rd); end
old = dir(fullfile(rd, [pid '__*.png']));
for k = 1:numel(old), delete(fullfile(rd, old(k).name)); end
spec.schema = 'mv4-panel-spec-1';
spec.panel_id = pid;
spec.stem = pid;
spec.W_mm = W;
spec.H_mm = H;
spec.origin = 'top-left';
spec.units = struct('length', 'mm', 'font', 'pt', 'line', 'pt');
spec.letter_zone_mm = [0 0 4 4];
spec.items = {};
spec.raster_dir = rd;
spec.pkg_dir = d;
end
