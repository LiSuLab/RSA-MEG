function out = v4_pkg_write(spec, V, readme, prov)
% V4_PKG_WRITE  Write $F/maps/<pid>/{spec.json, values.json, README.md}. Asserts that no item enters the 4 x 4 mm
% letter zone (images, colour bars, lines, markers, polygons by their extent; text by its anchor; the composer
% manifest checks text extents) and that every item lies inside the panel.
lz = spec.letter_zone_mm;
bad = {};
for k = 1:numel(spec.items)
    it = spec.items{k};
    switch it.type
        case {'image', 'colorbar'}
            b = [it.rect(1) it.rect(2) it.rect(1) + it.rect(3) it.rect(2) + it.rect(4)];
        case 'lines'
            Pp = cell2mat(it.polylines(:));
            b = [min(Pp(:, 1)) min(Pp(:, 2)) max(Pp(:, 1)) max(Pp(:, 2))];
        case {'markers', 'polygon'}
            xy = it.xy; if iscell(xy), xy = cell2mat(xy(:)); end
            b = [min(xy(:, 1)) min(xy(:, 2)) max(xy(:, 1)) max(xy(:, 2))];
        case 'text'
            b = [it.x it.y it.x it.y];
    end
    if b(1) < lz(3) && b(3) > lz(1) && b(2) < lz(4) && b(4) > lz(2), bad{end + 1} = sprintf('%d:%s', k, it.type); end %#ok<AGROW>
    assert(b(1) >= -1e-9 && b(2) >= -1e-9 && b(3) <= spec.W_mm + 1e-9 && b(4) <= spec.H_mm + 1e-9, ...
        'item %d (%s) leaves the %g x %g mm panel', k, it.type, spec.W_mm, spec.H_mm);
end
assert(isempty(bad), 'items in the letter zone: %s', strjoin(bad, ', '));
% text on the panel, derived from the drawn items (text items, colour-bar labels, tick labels and swatch labels), in
% drawing order without repeats; replaces the list the panel script declared (stage-1 text check)
T = {};
for k = 1:numel(spec.items)
    it = spec.items{k};
    switch it.type
        case 'text'
            T{end + 1} = it.str; %#ok<AGROW>
        case 'colorbar'
            if isfield(it, 'label') && ~isempty(it.label), T{end + 1} = it.label; end %#ok<AGROW>
            if isfield(it, 'ticklabels') && ~isempty(it.ticklabels)
                tl = it.ticklabels; if ischar(tl), tl = {tl}; end
                T = [T tl(:)']; %#ok<AGROW>
            end
            if isfield(it, 'below_swatch') && isstruct(it.below_swatch) && isfield(it.below_swatch, 'label')
                T{end + 1} = it.below_swatch.label; %#ok<AGROW>
            end
    end
end
[~, ia] = unique(T, 'stable');
V.text_on_panel = T(ia);
J = rmfield(spec, {'raster_dir', 'pkg_dir'});
J.provenance = prov;
out.spec = fullfile(spec.pkg_dir, 'spec.json');
fid = fopen(out.spec, 'w'); fwrite(fid, unicode2native(jsonencode(J, 'PrettyPrint', false), 'UTF-8')); fclose(fid);
V.provenance = prov;
V.spec_md5 = mv4_md5(out.spec);
out.values = fullfile(spec.pkg_dir, 'values.json');
fid = fopen(out.values, 'w'); fwrite(fid, unicode2native(jsonencode(V, 'PrettyPrint', true), 'UTF-8')); fclose(fid);
out.readme = fullfile(spec.pkg_dir, 'README.md');
fid = fopen(out.readme, 'w'); fwrite(fid, unicode2native(strjoin(readme, newline), 'UTF-8')); fwrite(fid, newline); fclose(fid);
end
