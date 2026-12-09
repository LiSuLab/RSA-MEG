function t = mv4_text_mm(fig, x, y, str, varargin)
% MV4_TEXT_MM  Text at (x, y) mm from the top-left corner of the figure (overlay axes in mm units).
S = mv4_style();
ov = getappdata(fig, 'overlay_ax');
if isempty(ov) || ~isvalid(ov)
    sz = getappdata(fig, 'size_mm');
    ov = axes(fig, 'Units', 'normalized', 'Position', [0 0 1 1], 'XLim', [0 sz(1)], 'YLim', [0 sz(2)], ...
        'YDir', 'reverse', 'Visible', 'off', 'HitTest', 'off');
    hold(ov, 'on');
    setappdata(fig, 'overlay_ax', ov);
end
t = text(ov, x, y, str, 'FontName', S.font, 'FontSize', S.fs_label, 'Color', S.ink, ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'Interpreter', 'none', varargin{:});
end
