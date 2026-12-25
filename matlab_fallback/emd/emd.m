function allmode = emd(Y, toModifyBC, typeSpline, numImf, maxSift)
%EMD  Plain-MATLAB stand-in for the compiled sifter of the published toolbox.
%
%   allmode = emd(Y, toModifyBC, typeSpline, numImf, maxSift)
%
%   cd_setup puts this folder on the path when matlab/eemd/emd.<mexext> does not
%   exist for the platform (macOS, MATLAB Online) or when it is called as
%   cd_setup('plain'). The work is done by CD_EMD, which returns the same
%   matrix as the compiled file, to the last bit.
%
%   See also CD_EMD, CD_SETUP, EEMD.

%   Causal decomposition analysis 2.0.

if nargin < 2, toModifyBC = 1; end
if nargin < 3, typeSpline = 2; end
if nargin < 4, numImf = 0; end
if nargin < 5, maxSift = 10; end
allmode = cd_emd(Y, toModifyBC, typeSpline, numImf, maxSift);
end
