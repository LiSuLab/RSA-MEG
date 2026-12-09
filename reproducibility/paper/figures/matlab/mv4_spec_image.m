function [spec, it] = mv4_spec_image(spec, rgb, rect, name)
% MV4_SPEC_IMAGE  Lossless raster item. rgb: H x W x 3 in [0, 1] (row 1 = top of the printed image) or uint8;
% written as PNG to work/rasters/<stem>__<name>.png; drawn by mv4_compose.py unsampled into rect = [x y w h]
% mm from the top-left. Records the effective resolution (pixels per inch along each axis).
if ~isa(rgb, 'uint8')
    assert(all(rgb(:) >= 0 & rgb(:) <= 1), 'rgb outside [0, 1]');
    rgb = uint8(round(double(rgb) * 255));
end
f = fullfile(spec.raster_dir, sprintf('%s__%s.png', spec.stem, name));
imwrite(rgb, f);
chk = imread(f);
assert(isequal(chk, rgb), 'PNG round trip changed the raster');
it.type = 'image';
it.file = f;
it.name = name;
it.rect = rect;
it.px = [size(rgb, 2) size(rgb, 1)];
it.dpi = [size(rgb, 2) / (rect(3) / 25.4), size(rgb, 1) / (rect(4) / 25.4)];
it.md5 = mv4_md5(f);
spec.items{end + 1} = it;
end
