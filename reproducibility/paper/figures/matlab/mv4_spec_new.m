function spec = mv4_spec_new(stem, W, H)
% MV4_SPEC_NEW  Start a figure specification (MATLAB computes, mv4_compose.py draws).
% MATLAB cannot embed images losslessly in a PDF (print -vector and exportgraphics both write 144-dpi
% JPEG images; test_pdf_export.m), so every figure is written as a spec: lossless PNG rasters for the
% maps plus vector items (lines, markers, text, colour bars), all positioned in mm from the top-left
% corner of a W x H mm page. mv4_compose.py renders the spec with matplotlib into the PDF (images
% embedded unsampled, Flate = lossless; text as TrueType text; lines as vector paths) and a 600-dpi PNG.
P = mv4_paths();
spec.stem = stem;
spec.W_mm = W;
spec.H_mm = H;
spec.items = {};
spec.raster_dir = fullfile(P.work, 'rasters');
if ~exist(spec.raster_dir, 'dir'), mkdir(spec.raster_dir); end
end
