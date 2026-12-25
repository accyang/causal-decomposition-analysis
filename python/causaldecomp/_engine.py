# -*- coding: utf-8 -*-
"""The numerical engine of causaldecomp: the published MATLAB causal
decomposition, reproduced so that it agrees with MATLAB at the level of the
IMF TIME SERIES, not only at the level of the final causal strengths.

It follows, function by function, the MATLAB code of this repository
(matlab/, version 1.0 as published with the paper in 2018):

    causal_decomposition.m
    eemd/eemd.m                         (RCADA fast EMD/EEMD, 2013)
    eemd/emd.mexw64                     (the compiled sifter)
    eemd/phasefcimf.m, pscoherence.m, nvar.m

WHAT AGREES WITH MATLAB R2026a (64-bit Windows), AND HOW

1. THE NOISE - IDENTICAL TO THE BIT. eemd.m calls rand('seed',1);
   randn('seed',1) at the start of EVERY call, which selects MATLAB's legacy
   generator: the Park-Miller minimal-standard multiplicative congruential
   generator (multiplier 16807, modulus 2^31-1, state 65536 for seed 1),
   uniform = state * (1/(2^31-1)), converted to normals by the Marsaglia
   polar method keeping ONLY THE FIRST variate of each accepted pair.
   Consequence worth knowing: because the seed is reset on every call, every
   eemd call on a record of the same length adds the SAME noise realisation -
   to s1, to s2, and to every residual re-decomposition.

   The polar method calls log(), and math libraries do not round it alike:
   the C library of Linux differs from MATLAB's in about one draw in a
   thousand, which is enough to move a slow mode (see 2). So log() is
   computed here in double-double arithmetic - additions, multiplications and
   divisions only, hence the same bits on every platform - and the draws
   where MATLAB's own log() rounds the other way (6,714 of the first
   10,000,000) are taken from a table shipped with the package
   (fixtures/randn_seed1_exceptions.npz). The stream is therefore MATLAB's,
   draw for draw, on Windows, Linux and macOS, as long as
   n * nensemble <= 10,000,000. Beyond that the platform's log() is used:
   still MATLAB's stream on Windows, a close but not identical one elsewhere.

2. THE SIFTER (emd.mexw64) - IDENTICAL TO THE BIT. The compiled file ships
   without source. _envelope() below is an independent implementation of the
   algorithm it executes, written so that it performs the same floating-point
   operations, in the same order and with the same operands:
     * extrema are STRICT (x[j] > both neighbours); plateaus are ignored;
     * knots = both end points plus the interior extrema; when there are at
       least 4 knots, each end value is replaced by the straight-line
       extrapolation through the two nearest extrema if that lies outside it
       (the Wu & Huang "modified linear extrapolation");
     * >= 4 knots: not-a-knot cubic spline, Thomas sweep with reciprocal
       multiplication; 3 knots: parabola in power form about the first knot;
       2 knots: the chord;
     * h -= (U+L)*0.5; a FIXED 10 sifts; numImf = fix(log2 n) columns,
       residue last.
   The input scaling uses MATLAB's own sum()/mean()/std() summation order
   (sequential up to 44 elements, four interleaved lanes above), because a
   one-bit change in std(Y) changes every ensemble member's input.

   Why bit-exactness matters: on even-length records the slowest modes are
   decided by a STRUCTURAL tie. A stage sifted with only a chord and a
   parabola leaves an exact quadratic residue; one sift of it is a parabola
   symmetric about (n-1)/2 whose two centre samples are mathematically
   equal, so the strict peak rule is decided by the last bit, and the two
   outcomes differ by 2^9 in that mode. An implementation that is merely
   accurate to 1e-15 resolves ~20% of ensemble members differently at n=512.

3. EVERYTHING DOWNSTREAM of the modes (phase coherence via hilbert/unwrap,
   normalised variances, the remove-and-redecompose loop, the 0.05 floor) is
   a line-for-line transcription of the MATLAB source. The variances are
   bit-exact; the phase layer uses NumPy's FFT and the C math library where
   MATLAB uses FFTW and MKL, so phase-coherence profiles and causal matrices
   agree to ~1e-14 rather than to the bit.

All of this is checked on the user's machine by verify.py against outputs
MATLAB produced (python -m causaldecomp --verify). The same sifter exists in
plain MATLAB as matlab/cd_emd.m.

Usage:
    from causaldecomp import eemd, emd, causal_decomposition
    imfs = eemd(y, 0.35, 1000)          # (numImf, n), MATLAB's orientation
    cm   = causal_decomposition(s1, s2, 0.35, 1000)   # (numImf-1, 4)
"""
import math
import os
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                    # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


# =========================================================================
# 1. MATLAB legacy v4 normal generator - randn('seed', s)
# =========================================================================
_M = 2147483647          # 2^31 - 1
_A = 16807
_INV_M = 1.0 / 2147483647.0

# seed -> initial generator state, VERIFIED values only. eemd.m's default
# seedNo is 1 and no function in the published code passes another.
_VERIFIED_STATE = {1: 65536}


@njit(cache=True)
def _randn_v4(n, state):
    """The generator with the platform's log(). On Windows this is MATLAB's
    stream draw for draw; on other platforms about one draw in a thousand
    differs in the last bits. Used only beyond the exception table."""
    out = np.empty(n)
    i = 0
    while i < n:
        state = (_A * state) % _M
        u1 = state * _INV_M
        state = (_A * state) % _M
        u2 = state * _INV_M
        v1 = 2.0 * u1 - 1.0
        v2 = 2.0 * u2 - 1.0
        s = v1 * v1 + v2 * v2
        if s < 1.0 and s > 0.0:
            out[i] = v1 * math.sqrt(-2.0 * math.log(s) / s)
            i += 1
    return out, state


# ---- log() without a math library: double-double arithmetic ----
# log(x) = e ln2 + 2 atanh(f), f = (m - 1)/(m + 1), x = m 2^e, m in
# [sqrt(1/2), sqrt(2)). Every step is an IEEE addition, multiplication or
# division of doubles (Dekker / Knuth error-free transformations), so the
# result has the same bits wherever IEEE doubles are used. It is the
# correctly rounded logarithm on every value tested (340,000 against 300-bit
# arithmetic). The constants are 1/(2k+1) and ln 2 as (high, low) pairs.
_SPLIT = 134217729.0                    # 2^27 + 1
_SQRT_HALF = 0.7071067811865476
_LN2_HI = 0.6931471805599453
_LN2_LO = 2.3190468138462996e-17
_ATANH_C = np.array([
    [1.0, 0.0],
    [0.3333333333333333, 1.850371707708594e-17],
    [0.2, -1.1102230246251566e-17],
    [0.14285714285714285, 7.93016446160826e-18],
    [0.1111111111111111, 6.1679056923619804e-18],
    [0.09090909090909091, -2.523234146875356e-18],
    [0.07692307692307693, -4.270088556250602e-18],
    [0.06666666666666667, 9.251858538542971e-19],
    [0.058823529411764705, 8.163404592832033e-19],
    [0.05263157894736842, 2.921639538487254e-18],
    [0.047619047619047616, 2.64338815386942e-18],
    [0.043478260869565216, 1.206764157201257e-18],
    [0.04, -8.326672684688674e-19],
    [0.037037037037037035, 2.05596856412066e-18],
    [0.034482758620689655, 4.785444071660157e-19],
    [0.03225806451612903, 8.953411488912552e-19],
    [0.030303030303030304, -8.410780489584519e-19],
    [0.02857142857142857, 8.921435019309293e-19],
    [0.02702702702702703, -1.50030138462859e-18],
])


@njit(cache=True)
def _two_prod(a, b):
    """a * b as (product, rounding error), exactly, without a fused multiply-add."""
    p = a * b
    t = _SPLIT * a
    ah = t - (t - a)
    al = a - ah
    t = _SPLIT * b
    bh = t - (t - b)
    bl = b - bh
    e = ah * bh - p
    e = e + ah * bl
    e = e + al * bh
    e = e + al * bl
    return p, e


@njit(cache=True)
def _log_dd(x):
    """log(x) for a positive, normal double; the same bits on every platform."""
    m, ex = math.frexp(x)
    if m < _SQRT_HALF:
        m = m * 2.0
        ex -= 1
    # f = (m - 1) / (m + 1)
    nh = m - 1.0
    dh = m + 1.0
    bb = dh - m
    dl = (m - (dh - bb)) + (1.0 - bb)
    q1 = nh / dh
    p, e = _two_prod(q1, dh)
    e = e + q1 * dl
    r = (nh - p) - e
    q2 = r / dh
    fh = q1 + q2
    fl = q2 - (fh - q1)
    # z = f * f
    p, e = _two_prod(fh, fh)
    e = e + 2.0 * (fh * fl)
    zh = p + e
    zl = e - (zh - p)
    # S = sum_k z^k / (2k + 1), Horner from the last term
    sh = _ATANH_C[18, 0]
    sl = _ATANH_C[18, 1]
    for k in range(17, -1, -1):
        p, e = _two_prod(sh, zh)
        e = e + (sh * zl + sl * zh)
        th = p + e
        tl = e - (th - p)
        ch = _ATANH_C[k, 0]
        s = th + ch
        bb = s - th
        e = (th - (s - bb)) + (ch - bb)
        e = e + (tl + _ATANH_C[k, 1])
        sh = s + e
        sl = e - (sh - s)
    # log(m) = 2 f S
    p, e = _two_prod(fh, sh)
    e = e + (fh * sl + fl * sh)
    lh = p + e
    ll = e - (lh - p)
    lh = lh * 2.0
    ll = ll * 2.0
    # + ex * ln 2
    fe = float(ex)
    p, e = _two_prod(fe, _LN2_HI)
    e = e + fe * _LN2_LO
    eh = p + e
    el = e - (eh - p)
    s = eh + lh
    bb = s - eh
    e = (eh - (s - bb)) + (lh - bb)
    e = e + (el + ll)
    return s + e


@njit(cache=True)
def _randn_v4_portable(n, state):
    """The generator with the double-double log(): identical on every
    platform, and identical to MATLAB except at the draws listed in the
    exception table."""
    out = np.empty(n)
    i = 0
    while i < n:
        state = (_A * state) % _M
        u1 = state * _INV_M
        state = (_A * state) % _M
        u2 = state * _INV_M
        v1 = 2.0 * u1 - 1.0
        v2 = 2.0 * u2 - 1.0
        s = v1 * v1 + v2 * v2
        if s < 1.0 and s > 0.0:
            out[i] = v1 * math.sqrt(-2.0 * _log_dd(s) / s)
            i += 1
    return out, state


# The exception table: fixtures/randn_seed1_exceptions.npz holds, for the first
# `draws` draws of randn('seed',1), the positions (idx) where MATLAB R2026a's
# value differs from _randn_v4_portable's, and MATLAB's value there (val). It
# was built from 10,000,000 draws written by MATLAB itself; sha256 is the
# digest of those draws as little-endian doubles.
_FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
_EXC = None


def _exceptions():
    """(idx, val, draws, sha256) of the exception table."""
    global _EXC
    if _EXC is None:
        with np.load(os.path.join(_FIX, 'randn_seed1_exceptions.npz')) as X:
            _EXC = (X['idx'].astype(np.int64), X['val'].astype(np.float64),
                    int(X['draws']), str(X['sha256']))
    return _EXC


# An optional reference stream. When CAUSALDECOMP_NOISE_STREAM names a .npy
# file holding the first N draws of randn('seed',1) written by MATLAB (or by
# this module on Windows), requests of up to N draws are served from it. It is
# needed only on Linux or macOS and only when n * nensemble exceeds the
# exception table. verify.py reports which source was used.
_STREAM = None


def noise_stream():
    """The memory-mapped reference stream, or None."""
    global _STREAM
    if _STREAM is None:
        p = os.environ.get('CAUSALDECOMP_NOISE_STREAM', '')
        _STREAM = np.load(p, mmap_mode='r') if p else False
    return _STREAM if _STREAM is not False else None


def noise_exact(n):
    """True when the first n draws are MATLAB's on this platform."""
    s = noise_stream()
    return (s is not None and n <= len(s)) or n <= _exceptions()[2] or os.name == 'nt'


def noise_source(n):
    s = noise_stream()
    if s is not None and n <= len(s):
        return f'reference stream {os.environ.get("CAUSALDECOMP_NOISE_STREAM")} ({len(s):,} draws)'
    limit = _exceptions()[2]
    if n <= limit:
        return f'built-in generator, the same on every platform (MATLAB\'s stream for the first {limit:,} draws)'
    return (f'built-in generator; draws beyond {limit:,} use this platform\'s log() - '
            + ('MATLAB\'s stream on Windows' if os.name == 'nt' else 'NOT bit-identical to MATLAB on this platform'))


_PREFIX = {}            # seed -> the longest stream generated so far
_WARNED = [False]


def matlab_legacy_randn(n, seed=1):
    """Exactly what randn('seed',seed); randn(1,n) returns in MATLAB."""
    if seed not in _VERIFIED_STATE:
        raise ValueError(f"seed {seed} not verified against MATLAB; only "
                         f"{sorted(_VERIFIED_STATE)} are")
    n = int(n)
    s = noise_stream()
    if s is not None and seed == 1 and n <= len(s):
        return np.array(s[:n], dtype=np.float64)
    have = _PREFIX.get(seed)
    if have is not None and n <= len(have):
        return have[:n].copy()
    idx, val, limit, _ = _exceptions()
    state0 = np.int64(_VERIFIED_STATE[seed])
    if seed != 1:                                    # no table for other seeds
        out, _ = _randn_v4(n, state0)
    elif n <= limit:
        out, _ = _randn_v4_portable(n, state0)
        k = int(np.searchsorted(idx, n))
        out[idx[:k]] = val[:k]
    else:
        head, st = _randn_v4_portable(limit, state0)
        head[idx] = val
        tail, _ = _randn_v4(n - limit, st)
        out = np.concatenate([head, tail])
        if os.name != 'nt' and not _WARNED[0]:
            _WARNED[0] = True
            import warnings
            warnings.warn(f'causaldecomp: {n:,} noise draws requested; beyond the first {limit:,} they are '
                          'computed with this platform\'s log() and are not bit-identical to MATLAB. '
                          'Set CAUSALDECOMP_NOISE_STREAM to a reference stream for exact reproduction.',
                          RuntimeWarning, stacklevel=2)
    if n <= 20_000_000:                              # keep at most 160 MB
        _PREFIX[seed] = out
        return out.copy()
    return out


_NOISE_CACHE = {}


def _ensemble_noise(n, ne, seed=1):
    """(ne, n) matrix of the normals eemd.m draws: row k is the k-th
    randn(1,xsize) call after re-seeding. Cached, because eemd re-seeds on
    every call and so every call on a length-n record uses the same rows."""
    key = (int(n), int(ne), int(seed))
    z = _NOISE_CACHE.get(key)
    if z is None:
        z = matlab_legacy_randn(n * ne, seed).reshape(ne, n)
        _NOISE_CACHE[key] = z
    return z


# =========================================================================
# 2. The RCADA sifter - emd(Y, toModifyBC=1, typeSpline=2, numImf, maxSift)
# =========================================================================
@njit(cache=True)
def _envelope(x, idx, cnt, is_max, out):
    """Envelope exactly as emd.mexw64 computes it, operation for operation.

    Floating-point operations are written in the SAME ORDER and with the SAME
    OPERANDS as the compiled sifter performs them (which uses plain double
    arithmetic without fused multiply-add) - e.g. (dy*6)/h rather than
    6*(dy/h), and multiplication by a precomputed reciprocal where the
    compiled code does that - because that order is what decides ties at
    candidate extrema. matlab/cd_emd.m is the same routine in MATLAB.
    """
    n = x.shape[0]
    m = cnt + 2
    tk = np.empty(m, np.int64)
    yk = np.empty(m)
    tk[0] = 0
    yk[0] = x[0]
    for k in range(cnt):
        tk[k + 1] = idx[k]
        yk[k + 1] = x[idx[k]]
    tk[m - 1] = n - 1
    yk[m - 1] = x[n - 1]

    # ---- end points: modified linear extrapolation ----
    if m >= 4:
        e1 = (yk[1] - yk[2]) / float(tk[1] - tk[2])
        e1 = e1 * float(tk[0] - tk[1]) + yk[1]
        e2 = (yk[m - 2] - yk[m - 3]) / float(tk[m - 2] - tk[m - 3])
        e2 = e2 * float(tk[m - 1] - tk[m - 2]) + yk[m - 2]
        if is_max:
            if e1 > yk[0]:
                yk[0] = e1
            if e2 > yk[m - 1]:
                yk[m - 1] = e2
        else:
            if yk[0] > e1:
                yk[0] = e1
            if yk[m - 1] > e2:
                yk[m - 1] = e2

    # ---- two knots: chord ----
    if m == 2:
        sl = (yk[1] - yk[0]) / float(tk[1] - tk[0])
        for j in range(n):
            out[j] = float(j - tk[0]) * sl + yk[0]
        return

    # ---- three knots: parabola in power form about the first knot ----
    if m == 3:
        a = float(tk[1] - tk[0])
        b = float(tk[2] - tk[0])
        d1 = yk[1] - yk[0]
        d2 = yk[2] - yk[0]
        t0 = (a / b) * d2
        bma = b - a
        c1 = (b / a) * d1
        c2 = d2 / b
        d1a = d1 / a
        c1 = c1 - t0
        inv = 1.0 / bma
        c2 = c2 - d1a
        c2 = c2 / bma
        c1 = c1 * inv
        for j in range(n):
            u = float(j - tk[0])
            out[j] = (u * c2 * u) + (u * c1 + yk[0])
        return

    # ---- not-a-knot solver: s = second derivatives ----
    N = m - 2
    C = np.empty(N)
    D = np.empty(N)
    h0i = tk[1] - tk[0]
    h1i = tk[2] - tk[1]
    h0 = float(h0i)
    h1 = float(h1i)
    q = (h0 * h0) / h1
    b0 = (h0 / h1) * float(h0i + h1i) + float(h0i + h1i) * 2.0
    C[0] = h1 - q
    g_next = ((yk[2] - yk[1]) * 6.0) / h1
    g_prev = ((yk[1] - yk[0]) * 6.0) / h0
    D[0] = g_next - g_prev
    C[0] = C[0] / b0
    D[0] = D[0] / b0
    g_prev = g_next
    hp_i = h1i                                  # h of the previous row
    for k in range(1, N - 1):                   # rows 1 .. N-2
        hn_i = tk[k + 2] - tk[k + 1]
        g_next = ((yk[k + 2] - yk[k + 1]) * 6.0) / float(hn_i)
        den = float(hn_i + hp_i) * 2.0 - float(hp_i) * C[k - 1]
        rhs = g_next - g_prev
        inv = 1.0 / den
        C[k] = float(hn_i) * inv
        D[k] = (rhs - float(hp_i) * D[k - 1]) * inv
        g_prev = g_next
        hp_i = hn_i
    # last row: not-a-knot at the right end
    hl_i = tk[m - 1] - tk[m - 2]
    hm_i = hp_i                                 # = tk[m-2] - tk[m-3]
    hl = float(hl_i)
    hm = float(hm_i)
    g_last = ((yk[m - 1] - yk[m - 2]) * 6.0) / hl
    D[N - 1] = g_last - g_prev
    r2 = (hl * hl) / hm
    rq = hl / hm
    a_l = hm - r2
    b_l = rq * float(hl_i + hm_i) + float(hl_i + hm_i) * 2.0
    b_l = b_l - a_l * C[N - 2]
    inv = 1.0 / b_l
    D[N - 1] = (D[N - 1] - a_l * D[N - 2]) * inv
    s = np.empty(m)
    s[m - 2] = D[N - 1]
    for k in range(N - 2, -1, -1):              # back substitution
        s[k + 1] = D[k] - C[k] * s[k + 2]
    s[0] = (float(h0i + h1i) * s[1] - h0 * s[2]) * (1.0 / h1)
    s[m - 1] = (float(hl_i + hm_i) * s[m - 2] - hl * s[m - 3]) * (1.0 / hm)

    # ---- evaluation: segment i covers [tk[i], tk[i+1]),
    #      the last segment also covers the final sample ----
    for i in range(m - 1):
        hi = float(tk[i + 1] - tk[i])
        ih = 1.0 / hi
        A = ((s[i + 1] - s[i]) / 6.0) * ih
        B = s[i] * 0.5
        Cc = (yk[i + 1] - yk[i]) * ih - ((s[i] * 2.0 + s[i + 1]) * hi) / 6.0
        Dd = yk[i]
        j0 = tk[i]
        j1 = tk[i + 1] if i < m - 2 else tk[i + 1] + 1
        if i > 0:
            out[j0] = Dd
            j0 += 1
        for j in range(j0, j1):
            tau = float(j - tk[i])
            out[j] = ((tau * A + B) * tau + Cc) * tau + Dd


@njit(cache=True)
def _sift(x, U, L, mx, mn):
    n = x.shape[0]
    nmx = 0
    nmn = 0
    for j in range(1, n - 1):
        if x[j] > x[j - 1] and x[j] > x[j + 1]:
            mx[nmx] = j
            nmx += 1
        if x[j] < x[j - 1] and x[j] < x[j + 1]:
            mn[nmn] = j
            nmn += 1
    _envelope(x, mx, nmx, True, U)
    _envelope(x, mn, nmn, False, L)
    y = np.empty(n)
    for j in range(n):
        y[j] = x[j] - (U[j] + L[j]) * 0.5
    return y


@njit(cache=True)
def _emd(x, num_imf, max_sift):
    n = x.shape[0]
    out = np.zeros((n, num_imf))
    U = np.empty(n)
    L = np.empty(n)
    mx = np.empty(n, np.int64)
    mn = np.empty(n, np.int64)
    r = x.copy()
    for k in range(num_imf - 1):
        hh = r.copy()
        for _ in range(max_sift):
            hh = _sift(hh, U, L, mx, mn)
        for j in range(n):
            out[j, k] = hh[j]
            r[j] = r[j] - hh[j]
    for j in range(n):
        out[j, num_imf - 1] = r[j]
    return out


def _num_imf(n, num_imf):
    return int(math.floor(math.log2(n))) if num_imf <= 0 else int(num_imf)


def emd(y, num_imf=0, max_sift=10):
    """emd.mexw64 with the published settings (toModifyBC=1, not-a-knot).
    Returns (n, numImf) like the MEX: columns are IMFs, last is the residue."""
    y = np.ascontiguousarray(np.asarray(y, float).ravel())
    return _emd(y, _num_imf(len(y), num_imf), int(max_sift))


# =========================================================================
# 3. eemd.m
# =========================================================================
@njit(cache=True)
def _msum(v):
    """MATLAB R2026a sum() of a real vector, bit for bit (verified on 95
    lengths from 1 to 5000): a plain sequential loop up to 44 elements; above
    that, four interleaved accumulators (element i goes to lane i mod 4)
    combined as ((a0 + a1) + a2) + a3."""
    n = v.shape[0]
    if n <= 44:
        s = 0.0
        for i in range(n):
            s += v[i]
        return s
    a0 = 0.0
    a1 = 0.0
    a2 = 0.0
    a3 = 0.0
    i = 0
    while i + 3 < n:
        a0 += v[i]
        a1 += v[i + 1]
        a2 += v[i + 2]
        a3 += v[i + 3]
        i += 4
    r = n - i
    if r > 0:
        a0 += v[i]
    if r > 1:
        a1 += v[i + 1]
    if r > 2:
        a2 += v[i + 2]
    return ((a0 + a1) + a2) + a3


@njit(cache=True)
def _mmean(v):
    return _msum(v) / v.shape[0]


@njit(cache=True)
def _mvar(v):
    mu = _mmean(v)
    d = np.empty(v.shape[0])
    for i in range(v.shape[0]):
        t = v[i] - mu
        d[i] = t * t
    return _msum(d) / (v.shape[0] - 1)


def matlab_sum(y):
    return float(_msum(np.ascontiguousarray(np.asarray(y, float).ravel())))


def matlab_mean(y):
    return float(_mmean(np.ascontiguousarray(np.asarray(y, float).ravel())))


def matlab_std(y):
    """MATLAB std(y), N-1 normalisation, bit for bit (same summation order)."""
    return math.sqrt(_mvar(np.ascontiguousarray(np.asarray(y, float).ravel())))


@njit(cache=True)
def _eemd_loop(Y, Z, noise_level, ystd, num_imf, max_sift):
    ne, n = Z.shape
    acc = np.zeros((n, num_imf))
    xend = np.empty(n)
    for k in range(ne):
        for j in range(n):
            xend[j] = Y[j] + (Z[k, j] * noise_level) * ystd
        imf = _emd(xend, num_imf, max_sift)
        for j in range(n):
            for q in range(num_imf):
                acc[j, q] = acc[j, q] + imf[j, q]
    for j in range(n):
        for q in range(num_imf):
            acc[j, q] = acc[j, q] / ne
    return acc


def eemd(y, noise_level, ne, num_imf=0, max_sift=10, seed=1, noise=None):
    """eemd.m, published defaults (EEMD not CEEMD, 10 sifts, not-a-knot,
    modified linear extrapolation, Gaussian noise, seed 1).
    Returns (numImf, n) - MATLAB eemd's orientation (after its final ').

    noise: None (default) = the exact MATLAB noise, bit for bit. Otherwise an
    (ne, n) array of standard normals to use instead - for SENSITIVITY
    analyses only; results are then no longer MATLAB's."""
    Y = np.ascontiguousarray(np.asarray(y, float).ravel())
    n = len(Y)
    nimf = _num_imf(n, num_imf)
    if noise_level == 0:
        return _emd(Y, nimf, int(max_sift)).T.copy()
    if noise is None:
        Z = _ensemble_noise(n, int(ne), seed)
    else:
        Z = np.ascontiguousarray(np.asarray(noise, float))
        if Z.shape != (int(ne), n):
            raise ValueError(f"noise must be ({int(ne)}, {n}), got {Z.shape}")
    acc = _eemd_loop(Y, Z, float(noise_level), matlab_std(Y), nimf,
                     int(max_sift))
    return acc.T.copy()


# =========================================================================
# 4. phasefcimf.m, pscoherence.m, nvar.m, causal_decomposition.m
# =========================================================================
def hilbert(x):
    """MATLAB hilbert(x) for a real vector."""
    x = np.asarray(x, float)
    n = len(x)
    X = np.fft.fft(x)
    hh = np.zeros(n)
    if n % 2 == 0:
        hh[0] = 1.0
        hh[1:n // 2] = 2.0
        hh[n // 2] = 1.0
    else:
        hh[0] = 1.0
        hh[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(X * hh)


def pscoherence(phasediff):
    z = np.exp(1j * np.asarray(phasediff))
    pcv = np.sum(z) / len(z)
    return abs(pcv), np.angle(pcv) / np.pi * 180.0


def phasefcimf(imf1, imf2):
    """imf1, imf2: (n, numImf) column-per-mode, residue last and excluded."""
    k = imf1.shape[1] - 1
    psi = np.zeros(k)
    pdi = np.zeros(k)
    for i in range(k):
        a1 = np.angle(hilbert(imf1[:, i]))
        a2 = np.angle(hilbert(imf2[:, i]))
        psi[i], pdi[i] = pscoherence(np.unwrap(a1) - np.unwrap(a2))
    return psi, pdi


def nvar(imf):
    """nvar.m: normalised variance of every column except the residue,
    with MATLAB's var() and sum() summation order."""
    v = np.array([_mvar(np.ascontiguousarray(imf[:, k])) for k in range(imf.shape[1])])
    return v[:-1] / _msum(np.ascontiguousarray(v[:-1]))


def _normalise(s):
    """s = s - mean(s); s = s / std(s), as causal_decomposition.m does."""
    s = np.asarray(s, float).ravel()
    s = s - matlab_mean(s)
    return s / matlab_std(s)


def common_noise(seed):
    """Noise source for sensitivity analysis: ONE alternative realisation,
    reused by every eemd call - the same structure eemd.m has (it re-seeds on
    every call), with a different random draw."""
    cache = {}

    def src(n, ne, call_id):
        key = (n, ne)
        if key not in cache:
            cache[key] = np.random.default_rng(seed).standard_normal((ne, n))
        return cache[key]
    return src


def independent_noise(seed):
    """Noise source for sensitivity analysis: a FRESH realisation for every
    eemd call (s1, s2 and each re-decomposition get independent noise) - what
    ensemble EMD is usually assumed to do, and what eemd.m does not do."""
    def src(n, ne, call_id):
        return np.random.default_rng([seed, call_id]).standard_normal((ne, n))
    return src


def causal_decomposition(s1, s2, rnoise, nensemble, return_details=False,
                         noise_source=None):
    """causal_decomposition.m (Ver 1.0, 7/11/2018). Returns the (numImf-1)x4
    causal matrix: [rel12, rel21, abs12, abs21] per paired IMF.

    noise_source: None (default) = MATLAB-exact. Otherwise a callable
    (n, ne, call_id) -> (ne, n) standard normals, e.g. common_noise(seed) or
    independent_noise(seed); call_id is 0 for s1, 1 for s2, 2+2i and 3+2i for
    the re-decompositions of IMF i. Sensitivity analyses only."""
    s1 = _normalise(s1)
    s2 = _normalise(s2)
    ne = nensemble if rnoise > 0 else 1
    n = len(s1)

    def _nz(call_id):
        if noise_source is None or rnoise <= 0:
            return None
        return noise_source(n, ne, call_id)
    imfs1 = eemd(s1, rnoise, ne, 0, noise=_nz(0)).T   # (n, numImf)
    imfs2 = eemd(s2, rnoise, ne, 0, noise=_nz(1)).T
    imfsize = imfs1.shape[1] - 1
    ps, pd = phasefcimf(imfs1, imfs2)
    v1 = nvar(imfs1)
    v2 = nvar(imfs2)
    w = v1 * v2
    p12 = np.zeros(imfsize)
    p21 = np.zeros(imfsize)
    ps12_all = np.zeros((imfsize, imfsize))
    ps21_all = np.zeros((imfsize, imfsize))
    for i in range(imfsize):
        s1r = s1 - imfs1[:, i]
        s2r = s2 - imfs2[:, i]
        imfs1r = eemd(s1r, rnoise, ne, 0, noise=_nz(2 + 2 * i)).T
        imfs2r = eemd(s2r, rnoise, ne, 0, noise=_nz(3 + 2 * i)).T
        ps12, _ = phasefcimf(imfs1, imfs2r)
        ps21, _ = phasefcimf(imfs1r, imfs2)
        ps12_all[i] = ps12
        ps21_all[i] = ps21
        p12[i] = math.sqrt(np.sum(w * (ps12 - ps) ** 2) / np.sum(w))
        p21[i] = math.sqrt(np.sum(w * (ps21 - ps) ** 2) / np.sum(w))
    cm = np.zeros((imfsize, 4))
    for i in range(imfsize):
        alpha = 1.0 if (p12[i] < 0.05 and p21[i] < 0.05) else 0.0
        den = 2 * alpha + p12[i] + p21[i]
        cm[i] = [(alpha + p12[i]) / den, (alpha + p21[i]) / den, p12[i], p21[i]]
    if return_details:
        return cm, dict(imfs1=imfs1, imfs2=imfs2, ps=ps, pd=pd, v1=v1, v2=v2,
                        ps12=ps12_all, ps21=ps21_all)
    return cm
