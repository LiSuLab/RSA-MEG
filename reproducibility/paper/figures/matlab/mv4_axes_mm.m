function ax = mv4_axes_mm(fig, x, y, w, h)
% MV4_AXES_MM  Axes placed in mm from the top-left corner of the figure (as figlib.axes_mm).
S = mv4_style();
sz = getappdata(fig, 'size_mm');
ax = axes(fig, 'Units', 'normalized', 'Position', [x/sz(1), 1-(y+h)/sz(2), w/sz(1), h/sz(2)]);
set(ax, 'FontName', S.font, 'FontSize', S.fs_tick, 'LineWidth', S.lw, 'XColor', S.ink, 'YColor', S.ink, ...
    'Color', 'none', 'TickDir', 'out', 'Box', 'off');
hold(ax, 'on');
end
