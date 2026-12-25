function allmode = cd_emd(Y, toModifyBC, typeSpline, numImf, maxSift)
%CD_EMD  Empirical mode decomposition in plain MATLAB, same arithmetic as the emd MEX file.
%
%   allmode = cd_emd(Y, toModifyBC, typeSpline, numImf, maxSift)
%
%   The published toolbox calls a compiled sifter (eemd/emd.mexw64, .mexw32,
%   .mexa64). CD_EMD performs the same decomposition without a MEX file, so
%   the toolbox also runs where no compiled sifter exists (macOS, MATLAB
%   Online). It takes the same arguments and returns the same matrix:
%
%   Y           signal (vector)
%   toModifyBC  1 (modified linear extrapolation of the end points)
%   typeSpline  2 (not-a-knot cubic spline)
%   numImf      number of columns returned; <= 0 gives fix(log2(n))
%   maxSift     number of sifting iterations (10 in the published code)
%   allmode     n-by-numImf, one mode per column, the residue last
%
%   Only toModifyBC = 1 and typeSpline = 2 are implemented. These are the
%   values eemd.m passes by default and the only ones the published
%   analyses used.
%
%   The floating-point operations are written in the order the MEX file
%   performs them, so the output is identical to emd.mexw64 to the last bit
%   (cd_verify checks this on your machine). cd_setup puts a wrapper named
%   emd on the path when the MEX file for your platform is missing.
%
%   The algorithm: strict local extrema; knots are the two end points plus
%   the interior extrema; with four or more knots each end value is replaced
%   by the straight line through the two nearest extrema when that line lies
%   outside it (Wu & Huang 2009); envelopes are not-a-knot cubic splines
%   (a parabola with three knots, a chord with two); a fixed number of sifts.
%
%   See also CD_SETUP, CD_VERIFY, EEMD, CAUSAL_DECOMPOSITION.

%   Causal decomposition analysis 2.0. See NOTICE.md for attribution.

if nargin < 2 || isempty(toModifyBC), toModifyBC = 1; end
if nargin < 3 || isempty(typeSpline), typeSpline = 2; end
if nargin < 4 || isempty(numImf),     numImf = 0;     end
if nargin < 5 || isempty(maxSift),    maxSift = 10;   end
if toModifyBC ~= 1 || typeSpline ~= 2
    error('causaldecomp:emd:unsupported', ...
        ['cd_emd implements toModifyBC = 1 and typeSpline = 2 only ' ...
         '(the published configuration); got toModifyBC = %g, typeSpline = %g.'], ...
        toModifyBC, typeSpline);
end

x = double(Y(:));
n = numel(x);
if numImf <= 0
    numImf = fix(log2(n));
end
t = (0:n-1)';                       % sample positions, counted from zero

allmode = zeros(n, numImf);
r = x;
for k = 1:numImf-1
    h = r;
    for it = 1:maxSift
        d  = h(2:n-1);
        lf = h(1:n-2);
        rt = h(3:n);
        U = envelope(h, find(d > lf & d > rt), true,  n, t);
        L = envelope(h, find(d < lf & d < rt), false, n, t);
        m = U + L;
        m = m * 0.5;
        h = h - m;
    end
    allmode(:,k) = h;
    r = r - h;
end
allmode(:,numImf) = r;
end


function out = envelope(x, idx, isMax, n, t)
% Envelope through the extrema at (zero-based) positions idx.
m  = numel(idx) + 2;                 % number of knots
tk = [0; idx; n-1];                  % knot positions, counted from zero
yk = [x(1); x(idx+1); x(n)];

% end points: modified linear extrapolation
if m >= 4
    e1 = (yk(2) - yk(3)) / (tk(2) - tk(3));
    e1 = e1 * (tk(1) - tk(2));
    e1 = e1 + yk(2);
    e2 = (yk(m-1) - yk(m-2)) / (tk(m-1) - tk(m-2));
    e2 = e2 * (tk(m) - tk(m-1));
    e2 = e2 + yk(m-1);
    if isMax
        if e1 > yk(1), yk(1) = e1; end
        if e2 > yk(m), yk(m) = e2; end
    else
        if yk(1) > e1, yk(1) = e1; end
        if yk(m) > e2, yk(m) = e2; end
    end
end

% two knots: the chord
if m == 2
    sl  = (yk(2) - yk(1)) / (tk(2) - tk(1));
    out = t * sl;
    out = out + yk(1);
    return
end

% three knots: a parabola in power form about the first knot
if m == 3
    a   = tk(2) - tk(1);
    b   = tk(3) - tk(1);
    d1  = yk(2) - yk(1);
    d2  = yk(3) - yk(1);
    t0  = (a / b) * d2;
    bma = b - a;
    c1  = (b / a) * d1;
    c2  = d2 / b;
    d1a = d1 / a;
    c1  = c1 - t0;
    iv  = 1.0 / bma;
    c2  = c2 - d1a;
    c2  = c2 / bma;
    c1  = c1 * iv;
    p   = t * c2;
    p   = p .* t;
    q   = t * c1;
    q   = q + yk(1);
    out = p + q;
    return
end

% four or more knots: not-a-knot cubic spline, s = second derivatives
N  = m - 2;
C  = zeros(N,1);
D  = zeros(N,1);
h0 = tk(2) - tk(1);
h1 = tk(3) - tk(2);
q  = (h0 * h0) / h1;
b0 = (h0 / h1) * (h0 + h1);
b0 = b0 + (h0 + h1) * 2.0;
C(1)  = h1 - q;
gNext = ((yk(3) - yk(2)) * 6.0) / h1;
gPrev = ((yk(2) - yk(1)) * 6.0) / h0;
D(1)  = gNext - gPrev;
C(1)  = C(1) / b0;
D(1)  = D(1) / b0;
gPrev = gNext;
hp = h1;
for k = 1:N-2
    hn    = tk(k+3) - tk(k+2);
    gNext = ((yk(k+3) - yk(k+2)) * 6.0) / hn;
    den   = (hn + hp) * 2.0;
    w     = hp * C(k);
    den   = den - w;
    rhs   = gNext - gPrev;
    iv    = 1.0 / den;
    C(k+1) = hn * iv;
    w     = hp * D(k);
    w     = rhs - w;
    D(k+1) = w * iv;
    gPrev = gNext;
    hp    = hn;
end
hl    = tk(m) - tk(m-1);
hm    = hp;
gLast = ((yk(m) - yk(m-1)) * 6.0) / hl;
D(N)  = gLast - gPrev;
r2    = (hl * hl) / hm;
rq    = hl / hm;
aL    = hm - r2;
bL    = rq * (hl + hm);
bL    = bL + (hl + hm) * 2.0;
w     = aL * C(N-1);
bL    = bL - w;
iv    = 1.0 / bL;
w     = aL * D(N-1);
w     = D(N) - w;
D(N)  = w * iv;
s = zeros(m,1);
s(m-1) = D(N);
for k = N-1:-1:1
    w      = C(k) * s(k+2);
    s(k+1) = D(k) - w;
end
w    = (h0 + h1) * s(2);
v    = h0 * s(3);
s(1) = (w - v) * (1.0 / h1);
w    = (hl + hm) * s(m-1);
v    = hl * s(m-2);
s(m) = (w - v) * (1.0 / hm);

% evaluation: segment i covers [tk(i), tk(i+1)); the last one also covers
% the final sample
hi = tk(2:m) - tk(1:m-1);
ih = 1.0 ./ hi;
sa = s(1:m-1);
sb = s(2:m);
A  = (sb - sa) / 6.0;
A  = A .* ih;
B  = sa * 0.5;
c1 = (yk(2:m) - yk(1:m-1)) .* ih;
c2 = sa * 2.0;
c2 = c2 + sb;
c2 = c2 .* hi;
c2 = c2 / 6.0;
Cc = c1 - c2;
cnt = hi;
cnt(m-1) = cnt(m-1) + 1;
seg = repelem((1:m-1)', cnt);
tau = t - tk(seg);
out = tau .* A(seg);
out = out + B(seg);
out = out .* tau;
out = out + Cc(seg);
out = out .* tau;
out = out + yk(seg);
out(tk(2:m-1)+1) = yk(2:m-1);        % interior knots take the knot value
end
