function y = rms(x, dim)
%RMS  Root-mean-square value (stand-in for MATLAB releases that do not have rms).
%
%   y = rms(x) is the root-mean-square of a vector, or of each column of a
%   matrix. y = rms(x, dim) works along dimension dim.
%
%   cd_setup adds this folder at the END of the path, and only when no rms
%   is installed.
%
%   See also CD_SETUP, CHECK_SEPARABILITY.

%   Causal decomposition analysis 2.0.

persistent checked
if isempty(checked)
    checked = true;
    others = which('rms', '-all');
    if numel(others) > 1
        warning('causaldecomp:standin:shadow', '%s', ...
            ['The stand-in rms of the causal decomposition toolbox is ahead of ' others{2} ...
             ' on the MATLAB path. Run cd_setup to put the path in order.']);
    end
end
if nargin < 2
    dim = find(size(x) ~= 1, 1);
    if isempty(dim)
        dim = 1;
    end
end
y = sqrt(mean(x .* conj(x), dim));
end
