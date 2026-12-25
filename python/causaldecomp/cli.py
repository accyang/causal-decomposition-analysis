# -*- coding: utf-8 -*-
"""Command line for causaldecomp.

    python -m causaldecomp data.csv                      two columns: series 1, series 2
    python -m causaldecomp data.csv --rnoise 0.35 --ne 1000 --plot out.png
    python -m causaldecomp s1.csv s2.csv                 one series per file
    python -m causaldecomp data.mat --vars DIDI PARA     variables from a .mat file
    python -m causaldecomp data.csv --select             run the paper's noise-level rule
    python -m causaldecomp --verify [--quick]            check against the MATLAB fixtures
"""
import argparse, json, os, sys
import numpy as np


def _load_series(paths, cols, mat_vars):
    if len(paths) == 1 and paths[0].lower().endswith('.mat'):
        from scipy.io import loadmat
        m = loadmat(paths[0])
        if not mat_vars or len(mat_vars) != 2:
            raise SystemExit('a .mat input needs --vars NAME1 NAME2')
        return (np.asarray(m[mat_vars[0]], float).ravel(),
                np.asarray(m[mat_vars[1]], float).ravel())
    if len(paths) == 2:
        return tuple(np.loadtxt(p, delimiter=None if p.endswith('.txt') else ',', ndmin=1).ravel()
                     for p in paths)
    p = paths[0]
    try:
        A = np.genfromtxt(p, delimiter=',', names=None, skip_header=0)
    except Exception:
        A = np.genfromtxt(p)
    if A.ndim == 1:
        raise SystemExit('need two numeric columns (or two files)')
    if np.isnan(A[0]).any():                   # header row
        A = A[1:]
    A = A[:, ~np.isnan(A).all(axis=0)]
    if cols is None:
        cols = (1, 2) if A.shape[1] >= 3 else (0, 1)      # skip a leading time column
    return A[:, cols[0]], A[:, cols[1]]


def main(argv=None):
    ap = argparse.ArgumentParser(prog='causaldecomp', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='*', help='CSV/TXT with two columns, two files, or a .mat')
    ap.add_argument('--vars', nargs=2, metavar='NAME', help='variable names in a .mat file')
    ap.add_argument('--cols', nargs=2, type=int, metavar='C', help='0-based columns for series 1, 2')
    ap.add_argument('--rnoise', type=float, default=0.35, help='EEMD noise level (paper: 0.35)')
    ap.add_argument('--ne', type=int, default=1000, help='ensemble size (paper: 1000)')
    ap.add_argument('--imf', type=int, help='IMF to report/plot (default: largest effect)')
    ap.add_argument('--select', action='store_true', help="apply the paper's noise-level rule first")
    ap.add_argument('--plot', metavar='FILE', help='save the three-panel figure')
    ap.add_argument('--json', metavar='FILE', help='write the causal matrix and reading as JSON')
    ap.add_argument('--verify', action='store_true', help='verify against the MATLAB fixtures')
    ap.add_argument('--quick', action='store_true', help='with --verify: canonical datasets only')
    a = ap.parse_args(argv)

    if a.verify:
        from .verify import run
        return 0 if run(quick=a.quick) else 1
    if not a.inputs:
        ap.print_help(); return 2

    from . import causal_decomposition, direction, choose_noise_level, __version__
    s1, s2 = _load_series(a.inputs, a.cols, a.vars)
    r = a.rnoise
    sel = None
    if a.select:
        sel = choose_noise_level(s1, s2, a.ne)
        r = sel['rnoise']
        print(f"noise-level rule: rnoise {r:.2f}  separability {sel['separability']:.4f}  "
              f"leakage {sel['leakage']:.4f}  {'meets' if sel['qualifies'] else 'does NOT meet'} the < 0.05 thresholds")
    cm = causal_decomposition(s1, s2, r, a.ne)
    rd = direction(cm)
    print(f'causal_decomposition_python_original {__version__}  n = {len(s1)}  rnoise = {r:.4g}  nensemble = {a.ne}')
    print(f"{'IMF':>4s} {'rel 1->2':>9s} {'rel 2->1':>9s} {'abs 1->2':>9s} {'abs 2->1':>9s}  reading")
    for row in rd:
        print(f"{row['imf']:4d} {row['rel12']:9.4f} {row['rel21']:9.4f} {row['abs12']:9.4f} "
              f"{row['abs21']:9.4f}  {row['direction']}")
    k = a.imf if a.imf else int(np.argmax(np.abs(cm[:, 0] - 0.5))) + 1
    print(f'largest effect at IMF {k}: rel 1->2 = {cm[k - 1, 0]:.4f}')
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(dict(version=__version__, n=int(len(s1)), rnoise=r, nensemble=a.ne,
                           causal_matrix=cm.tolist(), reading=rd,
                           selection=None if sel is None else
                           {k2: (v.tolist() if hasattr(v, 'tolist') else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
                            for k2, v in sel.items()}), f, indent=1)
        print('json ->', a.json)
    if a.plot:
        import matplotlib; matplotlib.use('Agg')
        from .plotting import plot_causal_decomposition
        fig, _ = plot_causal_decomposition(s1, s2, r, a.ne, imf=k, cm=cm,
                                           title=os.path.basename(a.inputs[0]))
        fig.savefig(a.plot, dpi=150); print('figure ->', a.plot)
    return 0


if __name__ == '__main__':
    sys.exit(main())
