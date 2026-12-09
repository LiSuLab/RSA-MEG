function S = mv4_style()
% MV4_STYLE  House style for the matlab_v4 figures (Nature: Arial, 5-7 pt text, 0.5-1 pt lines, mm sizes).
% Palettes are copied from the v3 figlib (figures/code/figlib.py: SEQ_BLUE, DIV_STOPS, SULC_GREYS) so the
% MATLAB panels use the same colours as the rest of the paper.
S.font      = 'Arial';
S.fs_tick   = 6.0;     % pt
S.fs_label  = 6.5;     % pt
S.fs_small  = 5.5;     % pt (secondary annotations)
S.fs_letter = 8.0;     % pt, bold lowercase panel letters (full figures only)
S.lw        = 0.5;     % pt, axes, outlines
S.lw_data   = 0.9;     % pt
S.dpi       = 600;     % PNG preview resolution (mv4_compose.py); map rasters are >= 600 dpi (topomaps ~670, cortex tiles 640)
S.ink       = hex2rgb('#191919');
S.ink2      = hex2rgb('#666666');
S.seq_stops = {'#f4f9ff','#cce3fd','#9dc8f7','#6aabf1','#338ced','#2370cd','#1757ac','#0e3d7e','#08264f'};
S.div_stops = {'#0e3d7e','#1b64be','#519ced','#b6d5f8','#efefef','#f7c1c1','#f07a7a','#d42f30','#8f1b1c'};
S.gyrus     = hex2rgb('#d4d4d4');
S.sulcus    = hex2rgb('#a8a8a8');
S.cmap_seq  = mv4_cmap(S.seq_stops, 256);
S.cmap_div  = mv4_cmap(S.div_stops, 256);
end

function c = hex2rgb(h)
h = strrep(h, '#', '');
c = [hex2dec(h(1:2)) hex2dec(h(3:4)) hex2dec(h(5:6))] / 255;
end
