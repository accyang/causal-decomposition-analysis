function r = corr(x, varargin)
%CORR  Pearson correlation between the columns of a matrix (stand-in for the Statistics Toolbox function).
%
%   r = corr(x) returns the matrix of pairwise linear correlation
%   coefficients between the columns of x. This is the only form the
%   causal decomposition toolbox uses (check_separability.m,
%   check_IMF_separability.m).
%
%   cd_setup adds this folder at the END of the path, and only when no corr
%   is installed, so the Statistics and Machine Learning Toolbox version is
%   used whenever it exists. The values agree with that version to rounding
%   (about 1e-15), not to the last bit.
%
%   See also CD_SETUP, CORRCOEF, CHECK_SEPARABILITY.

%   Causal decomposition analysis 2.0.

persistent checked
if isempty(checked)
    checked = true;
    others = which('corr', '-all');
    if numel(others) > 1
        warning('causaldecomp:standin:shadow', '%s', ...
            ['The stand-in corr of the causal decomposition toolbox is ahead of ' others{2} ...
             ' on the MATLAB path. Run cd_setup to put the path in order.']);
    end
end
if nargin > 1
    error('causaldecomp:corr:unsupported', ...
        ['This stand-in implements corr(x) only. The other forms need the ' ...
         'Statistics and Machine Learning Toolbox.']);
end
r = corrcoef(x);
end
