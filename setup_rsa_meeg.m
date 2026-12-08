function setup_rsa_meeg
%SETUP_RSA_MEEG Add this release root and examples to the MATLAB path.
root=fileparts(mfilename('fullpath'));addpath(root);addpath(fullfile(root,'examples'));
fprintf('RSA-MEEG %s: %s\n',rsa_meeg.version,root);
end
