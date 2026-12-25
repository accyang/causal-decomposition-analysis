# -*- coding: utf-8 -*-
"""Tests for causaldecomp. Every expected value was produced by the ORIGINAL
MATLAB code (R2026a running the published release), printed in the toolbox
manual, or stored with the original analysis in 2014.

    python tests/test_exact.py        or        pytest tests
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import causaldecomp as cd                                          # noqa: E402
from causaldecomp import selection as S                            # noqa: E402
from causaldecomp.verify import Reference                          # noqa: E402

FIX = Reference()

# the causal matrix printed in the toolbox manual (section 4.1, Didinium / Paramecium)
MANUAL = np.array([[0.4977, 0.5023, 0.0234, 0.0329],
                   [0.5931, 0.4069, 0.3063, 0.2102],
                   [0.4966, 0.5034, 0.0140, 0.0278],
                   [0.5006, 0.4994, 0.0068, 0.0044],
                   [0.4999, 0.5001, 0.0001, 0.0005]])


def test_legacy_randn_bit_exact():
    z = cd.matlab_legacy_randn(20000)
    assert np.array_equal(z, FIX['noise_first_20000'])
    assert z[0] == 0.97944887909532974


def test_emd_bit_exact_every_series():
    for nm in FIX.names('single_names'):
        assert np.array_equal(cd.emd(FIX['x_' + nm]), FIX['EMD_' + nm]), nm


def test_eemd_bit_exact_canonical_and_even_length():
    for nm in ('didi', 'wolf', 'hare', 'ar190a_x', 'ar512a_x'):
        assert np.array_equal(cd.eemd(FIX['x_' + nm], 0.35, 1000), FIX['EEMD_' + nm]), nm


def test_eemd_reproduces_imfs_stored_in_2014():
    # The 2014 file came from an older MATLAB; today's MATLAB matches it to
    # 4.4e-16, so the port is held to the same rounding-level agreement.
    imfs = cd.eemd(FIX['x_didi'], 0.35, 1000).T
    assert np.abs(imfs - FIX['didi_imfs1_stored_2014']).max() < 1e-12


def test_causal_matrix_matches_matlab_to_rounding():
    for nm in ('DIDIPARA', 'wolf_moose', 'lynx_hare'):
        cm = cd.causal_decomposition(FIX['a_' + nm], FIX['b_' + nm], 0.35, 1000)
        assert np.abs(cm - FIX['CM_' + nm]).max() < 1e-10, nm


def test_paper_examples_at_published_noise_levels():
    for nm, r in zip(FIX.names('example_names'), FIX['example_rnoise']):
        cm = cd.causal_decomposition(FIX['EX1_' + nm], FIX['EX2_' + nm], float(r), 1000)
        assert np.abs(cm - FIX['EXCM_' + nm]).max() < 1e-10, nm


def test_published_numbers():
    # Fig. 1 of the paper: Didinium -> Paramecium at IMF 2, rnoise 0.35 -> 0.593;
    # the whole matrix as the manual prints it
    d = cd.load_ecosystem_data()
    cm = cd.causal_decomposition(d['DIDI'], d['PARA'], 0.35, 1000)
    assert abs(cm[1, 0] - 0.593096) < 1e-5
    assert np.abs(cm - MANUAL).max() < 5.1e-5
    assert cd.direction(cm, imf=2)[0]['direction'] == '1 -> 2'


def test_selection_follows_the_repository_functions():
    assert np.array_equal(S.SEP_GRID, FIX['SEP_rnoise_DIDIPARA'])      # (0.05:0.05:1)', MATLAB's bits
    assert np.array_equal(S.ORT_GRID, FIX['ORT_rnoise_DIDIPARA'])
    a, b = FIX['EX1_lynx_hare'], FIX['EX2_lynx_hare']
    got = [cd.check_IMF_separability(a, 0.30, 1000), cd.check_IMF_separability(b, 0.30, 1000)]
    assert np.abs(np.array(got) - FIX['ISEP_lynx_hare']).max() < 1e-10
    g, sep = cd.check_separability(a, b)
    g2, ort = cd.check_ortho(a, b)
    assert np.abs(sep - FIX['SEP_lynx_hare']).max() < 1e-10
    assert np.abs(ort - FIX['ORT_lynx_hare']).max() < 1e-10


def test_reconstruction_and_shapes():
    x = np.sin(np.arange(300) / 7.0) + 0.2 * np.cos(np.arange(300) / 31.0)
    e = cd.emd(x)
    assert e.shape == (300, 8) and np.abs(e.sum(1) - x).max() < 1e-12
    assert cd.eemd(x, 0.2, 10).shape == (8, 300)


def test_matlab_reductions():
    x = FIX['x_ar512a_x']
    assert abs(cd.matlab_std(x) - 1.0) < 1e-12
    assert cd.matlab_sum(np.ones(100)) == 100.0


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS ', t.__name__)
    print(f'{len(tests)}/{len(tests)} passed')
