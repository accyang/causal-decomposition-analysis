# -*- coding: utf-8 -*-
"""causaldecomp - causal decomposition (Yang, Peng & Huang, Nature
Communications 2018) in Python, IDENTICAL to the published MATLAB code at the
level of the intrinsic mode functions.

    from causaldecomp import causal_decomposition, eemd, emd, load_ecosystem_data
    eco = load_ecosystem_data()                              # as "load ecosystem_data" in MATLAB
    cm = causal_decomposition(eco['DIDI'], eco['PARA'], 0.35, 1000)   # (numImf-1) x 4, as MATLAB

Columns of cm: [rel 1->2, rel 2->1, abs 1->2, abs 2->1] per paired IMF.
The MATLAB toolbox is in matlab/ of the same repository; both are checked
against one MATLAB-made reference file (python -m causaldecomp --verify here,
cd_verify there).
"""
import os as _os

from ._engine import (causal_decomposition, eemd, emd, phasefcimf, pscoherence,
                      nvar, hilbert, matlab_legacy_randn, matlab_std, matlab_mean,
                      matlab_sum, common_noise, independent_noise, noise_source,
                      noise_exact, HAVE_NUMBA)
from .selection import (check_separability, check_ortho, check_IMF_separability,
                        choose_noise_level, imf_separability, imf_leakage)
from . import plotting                    # matplotlib is imported only when a figure is drawn

__title__ = 'causal_decomposition_python_original'
__version__ = '2.0.0'
__all__ = ['causal_decomposition', 'eemd', 'emd', 'phasefcimf', 'pscoherence',
           'nvar', 'hilbert', 'matlab_legacy_randn', 'matlab_std', 'matlab_mean',
           'matlab_sum', 'common_noise', 'independent_noise', 'noise_source',
           'noise_exact', 'check_separability', 'check_ortho',
           'check_IMF_separability', 'choose_noise_level', 'imf_separability',
           'imf_leakage', 'direction', 'load_ecosystem_data', 'plotting', 'HAVE_NUMBA',
           '__version__', '__title__']


def load_ecosystem_data():
    """The data file of the MATLAB toolbox (ecosystem_data.mat), as a dict of
    1-D float arrays under MATLAB's variable names:

        DIDI, PARA, time_DIDIPARA      Didinium / Paramecium (Veilleux 1979)
        wolf, moose, time_WolfMoose    Isle Royale wolves and moose
        lynx, hare, year_LynxHare      Hudson's Bay Company lynx and hare

    In the paper's analyses the predator is series 1:
    causal_decomposition(d['DIDI'], d['PARA'], 0.35, 1000)."""
    import numpy as np
    from scipy.io import loadmat
    m = loadmat(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'fixtures', 'ecosystem_data.mat'),
                mat_dtype=True)
    return {k: np.asarray(v, float).ravel() for k, v in m.items() if not k.startswith('__')}


def direction(cm, imf=None, floor=0.05):
    """Read a causal matrix the way the paper does.

    For each paired IMF, rel 1->2 above 0.5 means series 1 drives series 2 at
    that time scale, below 0.5 the reverse, and 0.5 means no difference or no
    influence. The 0.05 floor is the published rule that sends both relative
    strengths to 0.5 when both absolute strengths are below 0.05 (it is
    applied inside causal_decomposition; here it only labels the rows).

    Returns a list of dicts, one per IMF (or the one requested)."""
    import numpy as np
    cm = np.asarray(cm, float)
    rows = range(cm.shape[0]) if imf is None else [int(imf) - 1]
    out = []
    for i in rows:
        r12, r21, a12, a21 = cm[i]
        floored = (a12 < floor) and (a21 < floor)
        if floored or abs(r12 - 0.5) < 1e-12:
            lab = 'none / no difference'
        else:
            lab = '1 -> 2' if r12 > 0.5 else '2 -> 1'
        out.append(dict(imf=i + 1, rel12=float(r12), rel21=float(r21), abs12=float(a12),
                        abs21=float(a21), floored=bool(floored), direction=lab))
    return out
