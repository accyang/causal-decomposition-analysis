function x = hilbert(xr, n)
%HILBERT  Discrete-time analytic signal (stand-in for the Signal Processing Toolbox function).
%
%   x = hilbert(xr) returns the analytic signal of the real data xr: the
%   real part of x is xr and the imaginary part is its Hilbert transform.
%   For a matrix it works along the columns. x = hilbert(xr, n) uses an
%   n-point transform (xr is truncated or padded with zeros).
%
%   cd_setup adds this folder at the END of the path, and only when no
%   hilbert is installed, so the Signal Processing Toolbox version is used
%   whenever it exists. The method is the standard one (Marple 1999): take
%   the FFT, double the positive frequencies, zero the negative ones, and
%   transform back.
%
%   See also CD_SETUP, PHASEFCIMF.

%   Causal decomposition analysis 2.0.

persistent checked
if isempty(checked)
    checked = true;
    others = which('hilbert', '-all');
    if numel(others) > 1
        warning('causaldecomp:standin:shadow', '%s', ...
            ['The stand-in hilbert of the causal decomposition toolbox is ahead of ' others{2} ...
             ' on the MATLAB path. Run cd_setup to put the path in order.']);
    end
end
if nargin < 2
    n = [];
end
if ~isreal(xr)
    xr = real(xr);
end
if ~ismatrix(xr)
    error('causaldecomp:hilbert:dims', 'This stand-in accepts vectors and matrices only.');
end
isRow = size(xr, 1) == 1;
if isRow
    xr = xr.';
end
if isempty(n)
    n = size(xr, 1);
end
X = fft(xr, n, 1);
g = zeros(n, 1);
if n > 0
    g(1) = 1;
    if mod(n, 2) == 0
        g(n/2 + 1) = 1;
        g(2:n/2) = 2;
    else
        g(2:(n + 1)/2) = 2;
    end
end
x = ifft(X .* g(:, ones(1, size(X, 2))), [], 1);
if isRow
    x = x.';
end
end
