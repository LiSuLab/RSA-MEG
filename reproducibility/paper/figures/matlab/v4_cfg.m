function C = v4_cfg()
% V4_CFG  Display constants of the v4 map panels (MAP_SPEC_V4 r4; FIG_RULINGS S0/S1). These are rules of the display,
% not data; each is listed in the package values.json under cfg_constants.
C.disp_thr_ratio = 0.5;          % Fig2e/FigS8: colour where group map / threshold >= 0.5 (display threshold; WN section 5)
C.ratio_line = 1;                % Fig2e/FigS8: white dashed iso-line at ratio = 1 (significance threshold)
C.b9_max_piece = 3;              % B9 display rule: pieces of <= 3 vertices omitted (MV4_TRUTH_DISPLAY)
C.smooth_iter = 20;              % outline smoothing for display: lazy 1-ring averaging iterations (point-spread outlines)
C.fig3a_clim_db = 10;            % Fig3a ratio colour limits +-10 dB with extend triangles (S0 D2)
C.figS7_clim_t = 6;              % FigS7 colour limits +-6 (t) with extend triangles (S0 D5)
C.midline_mm = 5;                % Fig4c midline rule |x| <= 5 mm (S0 K4, WN section 3)
C.hm_frac = 0.5;                 % Fig3a half-maximum (psf >= 0.5 x max)
C.lw_outline = 0.6;              % truth / cluster / ratio-line outlines (pt)
C.lw_patch = 0.5;                % Fig3a patch-union outline (pt), ink2 #666666 (S1 m8)
C.lw_psf = 0.7;                  % Fig3a PSF half-max outlines (pt)
C.dash = [1.6 1.0];              % dashed outlines (pt)
C.dashdot = [3.0 1.0 0.6 1.0];   % Fig3a JOINT dash-dot (pt)
C.letter_zone_mm = [0 0 4 4];    % reserved for EXEC-FIGD's panel letter (S1 m14)
C.col_meg = [110 35 151] / 255;  % FIG_SPEC entity colours: MEG #6e2397 (solid)
C.col_eeg = [181 77 152] / 255;  % EEG #b54d98 (dashed)
C.col_joint = [25 25 25] / 255;  % JOINT = ink #191919 (dash-dot), named "joint"
end
