function fig = mv4_figure(w_mm, h_mm)
% MV4_FIGURE  Invisible white figure of exact physical size (mm); printing keeps this size.
fig = figure('Visible', 'off', 'Units', 'centimeters', 'Position', [1 1 w_mm/10 h_mm/10], ...
    'Color', 'w', 'InvertHardcopy', 'off', 'PaperUnits', 'centimeters', ...
    'PaperSize', [w_mm/10 h_mm/10], 'PaperPosition', [0 0 w_mm/10 h_mm/10], 'Renderer', 'opengl');
try
    theme(fig, 'light');  % -batch sessions may default to the dark theme
catch
end
setappdata(fig, 'size_mm', [w_mm h_mm]);
end
