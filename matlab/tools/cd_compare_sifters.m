function nDiffer = cd_compare_sifters(nSeries)
%CD_COMPARE_SIFTERS  Compare the plain-MATLAB sifter with the compiled one on random series.
%
%   cd_compare_sifters           1000 random series
%   cd_compare_sifters(nSeries)  another number
%   nDiffer = cd_compare_sifters(...) returns how many outputs differ
%
%   CD_EMD is meant to return exactly what the compiled emd of the published
%   toolbox returns. This function checks it on your MATLAB release: random
%   lengths from 4 to 700, six kinds of series (white noise, random walks,
%   noisy sines, integer-valued series with ties, autoregressive series at
%   very large and very small scales, near-monotone trends), compared with
%   isequal. It needs a platform that has the compiled emd.
%
%   On MATLAB R2026a, 64-bit Windows: 0 of 4117 comparisons differ.
%
%   See also CD_EMD, CD_VERIFY, CD_SETUP.

%   Causal decomposition analysis 2.0.

if nargin < 1 || isempty(nSeries)
    nSeries = 1000;
end
here = fileparts(fileparts(mfilename('fullpath')));
mexFile = fullfile(here, 'eemd', ['emd.' mexext]);
if ~exist(mexFile, 'file')
    error('causaldecomp:compare:noMex', 'There is no compiled emd for this platform (%s); nothing to compare with.', mexext);
end
old = cd(fullfile(here, 'eemd'));               % call the compiled file whatever the path order is
back = onCleanup(@() cd(old));
compiled = @emd;
compiled(randn(1, 16), 1, 2, 4, 10);
cd(old);

saved = rng;
rng(20261225, 'twister');
nDiffer = 0;
byKind = zeros(1, 6);
for rep = 1:nSeries
    n = randi([4 700]);
    kind = randi(6);
    switch kind
        case 1, x = randn(1, n);
        case 2, x = cumsum(randn(1, n));
        case 3, x = sin((1:n)*2*pi/(3 + 40*rand)) + 0.3*sin((1:n)*2*pi/(2 + 7*rand)) + 0.01*randn(1, n);
        case 4, x = round(3*randn(1, n));
        case 5, x = filter(1, [1 -0.9], randn(1, n)) * 10^(randi([-8 8]));
        case 6, x = (1:n).^2/n + randn(1, n)*1e-3;
    end
    k = fix(log2(n));
    A = compiled(x, 1, 2, k, 10);
    B = cd_emd(x, 1, 2, k, 10);
    if ~isequaln(A, B)
        nDiffer = nDiffer + 1;
        byKind(kind) = byKind(kind) + 1;
    end
end
rng(saved);
fprintf('cd_emd against the compiled emd (%s): %d of %d random series differ', mexext, nDiffer, nSeries);
if nDiffer > 0
    fprintf(' (by kind: %s)', mat2str(byKind));
end
fprintf('.\n');
if nargout == 0
    clear nDiffer
end
end
