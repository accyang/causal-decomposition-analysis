# -*- coding: utf-8 -*-
"""GPU path: bit-identical to MATLAB / the CPU engine. Skipped without a usable GPU."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaldecomp import _engine as E                              # noqa: E402

try:
    from causaldecomp import gpu
    gpu.device(0)
    HAVE_GPU = True
except Exception:                                                  # no driver, no GPU, no NVRTC
    HAVE_GPU = False

from causaldecomp.verify import Reference                          # noqa: E402


def test_no_fma_in_ptx():
    assert 'fma.rn.f64' not in gpu.device(0).ptx


def test_eemd_identical_to_matlab():
    F = Reference()
    for nm in ('didi', 'para', 'wolf', 'lynx', 'ar190a_x'):
        g = gpu.eemd(F['x_' + nm], F.scalar('rnoise'), int(F.scalar('nensemble')))
        assert np.array_equal(g, F['EEMD_' + nm]), nm


def test_causal_matrix_identical_to_cpu():
    F = Reference()
    pairs = [(F['a_' + p], F['b_' + p]) for p in ('DIDIPARA', 'lynx_hare', 'ar190a')]
    for (a, b), cm in zip(pairs, gpu.causal_decomposition_batch(pairs, 0.35, 1000)):
        assert np.array_equal(cm, E.causal_decomposition(a, b, 0.35, 1000))


def test_member_chunking_does_not_change_bits():
    x = np.cumsum(np.random.default_rng(3).standard_normal(150))
    whole = gpu.eemd_batch([x], 0.35, 200)
    tiny = gpu.eemd_batch([x], 0.35, 200, mem_fraction=1e-6)       # forces one member per launch
    assert np.array_equal(whole, tiny) and np.array_equal(whole[0], E.eemd(x, 0.35, 200))


if __name__ == '__main__':
    if not HAVE_GPU:
        print('SKIP  no CUDA GPU / NVRTC available'); sys.exit(0)
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS ', t.__name__)
    print(f'{len(tests)}/{len(tests)} passed')
