function [spec, it] = v4_spec_image(spec, rgb, rect, name)
% V4_SPEC_IMAGE  Lossless raster item of a v4 package: MV4_SPEC_IMAGE (PNG round trip asserted, md5, px, dpi)
% with the file recorded relative to the package folder ('rasters/<pid>__<name>.png').
[spec, it] = mv4_spec_image(spec, rgb, rect, name);
rel = ['rasters/' spec.stem '__' name '.png'];
assert(strcmp(it.file, fullfile(spec.pkg_dir, rel)), 'raster path mismatch');
spec.items{end}.file = rel;
it.file_abs = it.file;
it.file = rel;
end
