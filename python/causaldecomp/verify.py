# -*- coding: utf-8 -*-
"""Verify this installation against outputs of the ORIGINAL MATLAB code.

The reference file (fixtures/matlab_reference.mat) was written by MATLAB
R2026a on 64-bit Windows running the published code of this repository
(matlab/causal_decomposition.m, eemd/eemd.m, the compiled eemd/emd, and the
selection functions in ortho_and_sparability_tests/) on 17 test series and 8
pairs at rnoise 0.35, nensemble 1000, and on the three predator-prey pairs of
the paper at their published noise levels. matlab/tools/cd_make_reference.m
rebuilds it. The MATLAB side of this repository checks itself against the
SAME file (cd_verify), so the two languages share one standard.

    python -m causaldecomp --verify            about 1 minute
    python -m causaldecomp --verify --quick    the canonical datasets only

What must be IDENTICAL (max |difference| exactly 0):
  the added noise, every EMD mode, every EEMD mode, the normalised variances.
What agrees to rounding (~1e-14) because NumPy's FFT / libm replace FFTW / MKL:
  phase-coherence profiles, causal matrices, separability / leakage curves.
"""
import hashlib, os, sys, time
import numpy as np
from . import _engine as E
from . import selection as S

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
REFERENCE = os.path.join(FIX, 'matlab_reference.mat')
ROUNDING = 1e-10          # far above rounding (~1e-15), far below any real change
QUICK_SINGLES = ('didi', 'para', 'wolf', 'moose', 'lynx', 'hare', 'ar190a_x')
QUICK_PAIRS = ('DIDIPARA', 'wolf_moose', 'lynx_hare')


class Reference:
    """The MATLAB reference file: R['name'] gives a float array shaped as
    MATLAB holds it (vectors as 1-D), R.names('single_names') a list of str."""

    def __init__(self, path=REFERENCE):
        from scipy.io import loadmat
        self.path = path
        self._m = loadmat(path, mat_dtype=True, squeeze_me=False)

    def __contains__(self, k):
        return k in self._m

    def __getitem__(self, k):
        a = np.asarray(self._m[k], float)
        return a.ravel() if 1 in a.shape else a

    def text(self, k):
        return str(np.atleast_1d(self._m[k])[0])

    def names(self, k):
        return [str(np.atleast_1d(x)[0]) for x in self._m[k].ravel()]

    def scalar(self, k):
        return float(np.asarray(self._m[k]).ravel()[0])


def run(verbose=True, quick=False, reference=REFERENCE):
    R = Reference(reference)
    RN, NE = R.scalar('rnoise'), int(R.scalar('nensemble'))
    names, pairs = R.names('single_names'), R.names('pair_names')
    if quick:
        names = [n for n in names if n in QUICK_SINGLES]
        pairs = [p for p in pairs if p in QUICK_PAIRS]
    say = print if verbose else (lambda *a, **k: None)
    ok_all = True
    t0 = time.time()
    say('causaldecomp verification against the original MATLAB')
    say(f'  reference: MATLAB {R.text("matlab_version")} on {R.text("matlab_computer")}, written {R.text("created")}')
    say(f'  code: {R.text("code")}')
    say(f'  configuration rnoise {RN}, nensemble {NE}; numba {"on" if E.HAVE_NUMBA else "OFF (slow)"}')

    ref_noise = R['noise_first_20000']
    say(f'  noise source: {E.noise_source(len(ref_noise))}')
    z = E.matlab_legacy_randn(len(ref_noise))
    same = np.array_equal(z, ref_noise)
    ok_all &= same
    say(f'  [{"OK" if same else "FAIL"}] noise randn(\'seed\',1), {len(z):,} draws: '
        f'{"bit-identical" if same else "DIFFERS"}')
    if not quick and E.HAVE_NUMBA and E.noise_stream() is None:
        _, _, limit, sha = E._exceptions()
        got = hashlib.sha256(E.matlab_legacy_randn(limit).astype('<f8').tobytes()).hexdigest()
        ok_all &= got == sha
        say(f'  [{"OK" if got == sha else "FAIL"}] noise, all {limit:,} draws of the built-in generator: '
            f'SHA-256 {"equals" if got == sha else "DIFFERS from"} that of MATLAB\'s stream')

    worst_emd = worst_eemd = 0.0
    for nm in names:
        x = R['x_' + nm]
        d1 = np.abs(E.emd(x) - R['EMD_' + nm]).max()
        d2 = np.abs(E.eemd(x, RN, NE) - R['EEMD_' + nm]).max()
        worst_emd = max(worst_emd, d1); worst_eemd = max(worst_eemd, d2)
        say(f'  [{"OK" if d1 == 0 and d2 == 0 else "FAIL"}] {nm:10s} n={len(x):4d}  '
            f'EMD max|diff| {d1:.1e}  EEMD max|diff| {d2:.1e}')
    ok_all &= (worst_emd == 0.0 and worst_eemd == 0.0)

    worst_v = worst_ps = worst_cm = 0.0
    agree = tot = 0
    for nm in pairs:
        cm, D = E.causal_decomposition(R['a_' + nm], R['b_' + nm], RN, NE, return_details=True)
        dv = max(np.abs(D['v1'] - R['V1_' + nm]).max(), np.abs(D['v2'] - R['V2_' + nm]).max())
        dps = np.abs(D['ps'] - R['PS_' + nm]).max()
        CM = R['CM_' + nm]
        dcm = np.abs(cm - CM).max()
        agree += int(np.sum(np.sign(cm[:, 0] - 0.5) == np.sign(CM[:, 0] - 0.5))); tot += CM.shape[0]
        worst_v = max(worst_v, dv); worst_ps = max(worst_ps, dps); worst_cm = max(worst_cm, dcm)
        say(f'  [{"OK" if dv == 0 and dcm <= ROUNDING else "FAIL"}] pair {nm:11s} '
            f'variances {dv:.1e}  phase profile {dps:.1e}  causal matrix {dcm:.1e}')
    ok_all &= (worst_v == 0.0 and worst_cm <= ROUNDING and worst_ps <= ROUNDING)

    ex = R.names('example_names')
    ex_r = R['example_rnoise']
    for nm, r in zip(ex, ex_r):
        cm = E.causal_decomposition(R['EX1_' + nm], R['EX2_' + nm], float(r), NE)
        CM = R['EXCM_' + nm]
        d = np.abs(cm - CM).max()
        agree += int(np.sum(np.sign(cm[:, 0] - 0.5) == np.sign(CM[:, 0] - 0.5))); tot += CM.shape[0]
        ok_all &= d <= ROUNDING
        say(f'  [{"OK" if d <= ROUNDING else "FAIL"}] paper example {nm:11s} rnoise {float(r):.2f}: causal matrix {d:.1e}')

    if 'didi_imfs1_stored_2014' in R:
        d = np.abs(E.eemd(R['x_didi'], 0.35, 1000).T - R['didi_imfs1_stored_2014']).max()
        say(f'  [{"OK" if d == 0 else ("ok" if d <= ROUNDING else "FAIL")}] IMFs stored with the original analysis in 2014: max|diff| {d:.1e}')
        ok_all &= d <= ROUNDING

    if not quick:
        wsel = 0.0
        for nm, r in zip(ex, ex_r):
            a, b = R['EX1_' + nm], R['EX2_' + nm]
            g, sep = S.check_separability(a, b)
            g2, ort = S.check_ortho(a, b)
            isep = np.array([S.check_IMF_separability(a, float(r), NE), S.check_IMF_separability(b, float(r), NE)])
            dg = max(np.abs(g - R['SEP_rnoise_' + nm]).max(), np.abs(g2 - R['ORT_rnoise_' + nm]).max())
            ds = np.abs(sep - R['SEP_' + nm]).max(); do = np.abs(ort - R['ORT_' + nm]).max()
            di = np.abs(isep - R['ISEP_' + nm]).max()
            wsel = max(wsel, ds, do, di)
            ok_all &= dg == 0.0
            say(f'  [{"OK" if max(ds, do, di) <= ROUNDING and dg == 0 else "FAIL"}] selection {nm:11s} '
                f'noise grid {dg:.1e}  separability curve {ds:.1e}  leakage curve {do:.1e}  one-series separability {di:.1e}')
        ok_all &= wsel <= ROUNDING

    say(f'  direction agreement on the causal matrices: {agree}/{tot} IMFs   [{time.time() - t0:.0f} s]')
    say('RESULT: ' + ('IDENTICAL to the original MATLAB at the IMF level; downstream agrees to rounding.'
                      if ok_all else 'MISMATCH - do not use this installation for reproduction work.'))
    return bool(ok_all)


if __name__ == '__main__':
    sys.exit(0 if run(quick='--quick' in sys.argv) else 1)
