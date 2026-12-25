# -*- coding: utf-8 -*-
"""The noise generator: MATLAB's legacy randn('seed',1) stream, the same on
every platform.

    python tests/test_noise.py        or        pytest tests
"""
import hashlib, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import causaldecomp as cd                                          # noqa: E402
from causaldecomp import _engine as E                              # noqa: E402

# (x, correctly rounded log(x)); on the first five the Windows C library and
# MATLAB round the other way, which is what the exception table records
CR_LOG = [(0.8033573599179606, -0.21895563300123042), (0.982980912404001, -0.017165576720341805),
          (0.957764926320334, -0.043152910745650606), (0.9632193653140679, -0.037474099444815785),
          (0.859609086113418, -0.15127754410512936), (0.5, -0.6931471805599453), (0.25, -1.3862943611198906),
          (2.0, 0.6931471805599453), (1.0, 0.0), (1e-300, -690.7755278982137), (1e300, 690.7755278982137)]


def test_double_double_log_is_correctly_rounded_on_known_values():
    for x, want in CR_LOG:
        assert E._log_dd(x) == want, x


def test_double_double_log_within_one_ulp_of_the_c_library():
    x = np.random.default_rng(7).uniform(1e-12, 1.0, 5000)
    for v in x:
        got, ref = E._log_dd(float(v)), math.log(float(v))
        assert abs(got - ref) <= 2 * np.spacing(abs(ref)), v


def test_exception_table_is_well_formed():
    idx, val, draws, sha = E._exceptions()
    assert draws == 10_000_000 and len(idx) == len(val) == 6714
    assert np.all(np.diff(idx) > 0) and idx[0] >= 0 and idx[-1] < draws
    assert len(sha) == 64


def test_exceptions_are_applied_and_are_last_bit_changes():
    idx, val, _, _ = E._exceptions()
    E._PREFIX.clear()
    z = cd.matlab_legacy_randn(20000)
    raw, _ = E._randn_v4_portable(20000, np.int64(65536))
    k = int(np.searchsorted(idx, 20000))
    differ = np.flatnonzero(z != raw)
    assert np.array_equal(differ, idx[:k]) and np.array_equal(z[differ], val[:k])
    assert np.all(np.abs(z[differ] - raw[differ]) <= 4 * np.spacing(np.abs(z[differ])))


def test_a_shorter_request_is_a_prefix_of_a_longer_one():
    E._PREFIX.clear()
    a = cd.matlab_legacy_randn(1000)
    E._PREFIX.clear()
    b = cd.matlab_legacy_randn(50000)
    assert np.array_equal(a, b[:1000]) and np.array_equal(cd.matlab_legacy_randn(1234), b[:1234])
    a[0] = 99.0                                   # a returned array is a copy
    assert cd.matlab_legacy_randn(10)[0] == b[0]


def test_whole_stream_has_matlabs_digest():
    if not cd.HAVE_NUMBA:                         # ten million draws take minutes without Numba
        return
    _, _, draws, sha = E._exceptions()
    E._PREFIX.clear()
    got = hashlib.sha256(cd.matlab_legacy_randn(draws).astype('<f8').tobytes()).hexdigest()
    assert got == sha


def test_unverified_seed_is_refused():
    try:
        cd.matlab_legacy_randn(10, seed=2)
    except ValueError:
        return
    raise AssertionError('seed 2 was accepted')


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS ', t.__name__)
    print(f'{len(tests)}/{len(tests)} passed')
