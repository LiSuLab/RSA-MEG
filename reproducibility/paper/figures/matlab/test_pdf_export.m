function test_pdf_export()
% TEST_PDF_EXPORT  Which MATLAB PDF route embeds an image losslessly at its native resolution?
P = mv4_setup();
S = mv4_style();
rng(1);
idx = randi(256, 300, 300);
rgb = reshape(S.cmap_seq(idx, :), [300 300 3]);
fig = mv4_figure(30, 20);
ax = mv4_axes_mm(fig, 2, 2, 12.7, 12.7);           % 300 px over 12.7 mm = 600 dpi
mv4_place_rgb(ax, rgb);
mv4_text_mm(fig, 22, 8, 'text', 'FontSize', 6);
imwrite(rgb, fullfile(P.work, 'test_pdf_export_src.png'));
exportgraphics(fig, fullfile(P.work, 'test_pdf_export_eg600.pdf'), 'ContentType', 'vector', 'Resolution', 600);
print(fig, fullfile(P.work, 'test_pdf_export_print_r600.pdf'), '-dpdf', '-vector', '-r600');
close(fig);
end
