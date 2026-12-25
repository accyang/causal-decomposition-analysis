# -*- coding: utf-8 -*-
"""Packaging checks: the files the package needs at run time are inside it,
and they are the same files the MATLAB side uses.

    python tests/test_packaging.py        or        pytest tests
"""
import hashlib, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import causaldecomp as cd                                          # noqa: E402
from causaldecomp import verify as V                               # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))                      # present in a checkout, absent for a wheel


def _sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_fixtures_are_installed():
    for fn in ('matlab_reference.mat', 'ecosystem_data.mat', 'randn_seed1_exceptions.npz'):
        assert os.path.isfile(os.path.join(V.FIX, fn)), fn


def test_reference_file_reads_as_matlab_wrote_it():
    R = V.Reference()
    assert R.scalar('rnoise') == 0.35 and int(R.scalar('nensemble')) == 1000
    assert len(R.names('single_names')) == 17 and len(R.names('pair_names')) == 8
    assert R.names('example_names') == ['DIDIPARA', 'wolf_moose', 'lynx_hare']
    assert R['x_didi'].shape == (71,) and R['EMD_didi'].shape == (71, 6) and R['EEMD_didi'].shape == (6, 71)
    assert R['CM_DIDIPARA'].shape == (5, 4) and R['x_didi'].dtype == np.float64
    assert 'R2026a' in R.text('matlab_version')


def test_ecosystem_data_is_the_matlab_toolbox_file():
    d = cd.load_ecosystem_data()
    assert sorted(d) == ['DIDI', 'PARA', 'hare', 'lynx', 'moose', 'time_DIDIPARA', 'time_WolfMoose', 'wolf',
                         'year_LynxHare']
    assert all(v.dtype == np.float64 and v.ndim == 1 for v in d.values())
    assert (len(d['DIDI']), len(d['wolf']), len(d['lynx'])) == (71, 53, 21)
    R = V.Reference()                                               # the series the reference was computed from
    for nm, a, b in (('DIDIPARA', 'DIDI', 'PARA'), ('wolf_moose', 'wolf', 'moose'), ('lynx_hare', 'lynx', 'hare')):
        assert np.array_equal(d[a], R['EX1_' + nm]) and np.array_equal(d[b], R['EX2_' + nm]), nm
    other = os.path.join(REPO, 'matlab', 'ecosystem_data.mat')
    if os.path.isfile(other):                                       # a checkout: one file, two places
        assert _sha(other) == _sha(os.path.join(V.FIX, 'ecosystem_data.mat'))


def test_version_is_consistent():
    assert cd.__version__ == '2.0.0'
    p = os.path.join(os.path.dirname(HERE), 'pyproject.toml')
    if os.path.isfile(p):
        with open(p, encoding='utf-8') as f:
            assert 'version = "2.0.0"' in f.read()


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS ', t.__name__)
    print(f'{len(tests)}/{len(tests)} passed')
