# -*- coding: utf-8 -*-
"""Noise-level selection, as the published MATLAB functions do it.

The paper chooses the EEMD noise level r by two diagnostics computed over a
grid of r (Yang, Peng & Huang 2018, Fig. 1d-e, Methods):

  separability   root-mean-square of the pairwise |correlation| between the
                 IMFs of a series (check_separability.m); the paper asks for
                 < 0.05 and takes the minimum;
  orthogonality  non-orthogonal leakage of the IMFs (ratio1.m, Huang et al.
                 1998; check_ortho.m); the paper asks for < 0.05.

These are transcriptions of the functions in ortho_and_sparability_tests/ of
this repository - check_separability.m, check_ortho.m,
check_IMF_separability.m and ratio1.m - with the bit-exact eemd underneath.
check_separability and check_ortho return the PRODUCT of the two series'
values, over the grid 0.05:0.05:1 with 1000 ensemble members, and INCLUDE the
residue column in the IMF set, exactly as coded; check_IMF_separability
takes one series and one noise level and EXCLUDES the residue. corr() and
rms() are computed with NumPy, so the values agree with MATLAB to ~1e-15
rather than to the bit (see verify.py).
"""
import numpy as np
from . import _engine as E


def matlab_colon(a, d, b):
    """MATLAB's colon operator a:d:b for doubles, bit for bit: the element
    count is rounded, and the values are built from BOTH ends - the first half
    as a + i*d, the second half as b - (n-1-i)*d. This matters: 0.05:0.05:1
    gives 0.35000000000000003 and 0.6499999999999999, not the literals, and a
    one-bit change in the noise level moves every ensemble member's input by a
    bit, which can flip a tie in the slowest modes (verified on the lynx
    series: 2.6e-4 in an IMF between the two values)."""
    q = (b - a) / d
    n = int(round(q)) + 1 if abs(q - round(q)) < 1e-9 else int(np.floor(q)) + 1
    out = np.empty(n)
    half = n // 2
    for i in range(n):
        out[i] = a + i * d if i < half else b - (n - 1 - i) * d
    return out


SEP_GRID = matlab_colon(0.05, 0.05, 1.0)      # check_separability.m: (0.05:0.05:1)'
ORT_GRID = matlab_colon(0.05, 0.05, 1.0)      # check_ortho.m:        (0.05:0.05:1)'
NE_DEFAULT = 1000


def _imfs(s, r, ne):
    """eemd(s, r, ne, 0)' as the MATLAB functions call it: (n, numImf)."""
    if r > 0:
        return E.eemd(s, r, ne).T
    return E.eemd(s, 0, 1).T


def imf_separability(imfs):
    """rms of the upper-triangle |corr| between IMF columns (residue included,
    as check_separability.m does)."""
    c = np.abs(np.corrcoef(imfs.T))
    u = c[np.triu_indices(c.shape[0], 1)]
    u = u[u != 0]                                  # MATLAB: pcu(pcu==0) = []
    return float(np.sqrt(np.mean(u ** 2)))


def imf_leakage(imfs):
    """ratio1.m: |sum_{i<j} <c_i, c_j>| / sum_t (sum_i c_i(t))^2."""
    c = np.asarray(imfs, float)
    a1 = 0.0
    k = c.shape[1]
    for i in range(k - 1):
        for j in range(i + 1, k):
            a1 += E.matlab_sum(c[:, i] * c[:, j])
    tot = np.sum(c, axis=1)
    return abs(a1) / E.matlab_sum(tot * tot)


def check_IMF_separability(s, rnoise, nensemble):
    """check_IMF_separability.m: rms of the pairwise |corr| between the IMFs
    of ONE series at one noise level, the residue excluded."""
    a = E._normalise(s)
    return imf_separability(_imfs(a, rnoise, nensemble)[:, :-1])


def check_separability(s1, s2, nensemble=NE_DEFAULT, grid=SEP_GRID):
    """check_separability.m: returns (rnoise grid, product of the two series'
    IMF separability at each level)."""
    a = E._normalise(s1); b = E._normalise(s2)
    r = np.array([imf_separability(_imfs(a, g, nensemble)) *
                  imf_separability(_imfs(b, g, nensemble)) for g in grid])
    return np.asarray(grid, float), r


def check_ortho(s1, s2, nensemble=NE_DEFAULT, grid=ORT_GRID):
    """check_ortho.m: returns (rnoise grid, product of the two series'
    non-orthogonal leakage at each level)."""
    a = E._normalise(s1); b = E._normalise(s2)
    r = np.array([imf_leakage(_imfs(a, g, nensemble)) *
                  imf_leakage(_imfs(b, g, nensemble)) for g in grid])
    return np.asarray(grid, float), r


def choose_noise_level(s1, s2, nensemble=NE_DEFAULT, sep_max=0.05, leak_max=0.05):
    """The paper's stated rule: the noise level with the smallest separability
    among levels whose separability and leakage are both below the thresholds;
    if none qualifies, the separability minimum, flagged.

    Returns dict(rnoise, separability, leakage, qualifies, grid, sep, leak)."""
    g, sep = check_separability(s1, s2, nensemble)
    g2, leak = check_ortho(s1, s2, nensemble)
    leak_on_grid = np.array([leak[np.argmin(np.abs(g2 - x))] for x in g])
    ok = (sep < sep_max) & (leak_on_grid < leak_max)
    if ok.any():
        i = int(np.argmin(np.where(ok, sep, np.inf)))
        q = True
    else:
        i = int(np.argmin(sep))
        q = False
    return dict(rnoise=float(g[i]), separability=float(sep[i]), leakage=float(leak_on_grid[i]),
                qualifies=q, grid=g, sep=sep, leak=leak_on_grid)
