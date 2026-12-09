% MV4_SMOKE  environment check (version, renderer, fonts, FieldTrip path)
P = mv4_setup();
fprintf('MATLAB %s\n', version);
fprintf('FieldTrip: %s\n', which('ft_prepare_layout'));
fprintf('ft_trackusage -> %s\n', which('ft_trackusage'));
f = listfonts; fprintf('Arial: %d  Helvetica: %d\n', any(strcmp(f,'Arial')), any(strcmp(f,'Helvetica')));
fig = figure('Visible','off','Units','centimeters','Position',[0 0 4 3]);
ax = axes(fig); [x,y,z] = sphere(40); surf(ax,x,y,z,'EdgeColor','none'); camlight(ax,'headlight'); lighting(ax,'gouraud'); material(ax,'dull'); axis(ax,'equal','off');
ri = rendererinfo(ax); disp(ri);
exportgraphics(fig, fullfile(P.work,'smoke_sphere.png'), 'Resolution', 300);
close(fig);
fprintf('prefdir: %s\n', prefdir);
fprintf('fieldtripprefs exists: %d\n', exist(fullfile(prefdir,'fieldtripprefs.mat'),'file'));
