function mv4_place_rgb(ax, rgb)
% MV4_PLACE_RGB  Show an RGB raster (row 1 = top row of the printed tile) in axes made by MV4_AXES_MM.
% MV4_AXES_MM leaves the axes on hold, so image() does not set YDir itself; without YDir 'reverse' the
% raster would be shown upside down. Equal aspect, no axes.
image(ax, rgb);
set(ax, 'YDir', 'reverse');
axis(ax, 'image', 'off');
end
