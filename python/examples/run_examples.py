# -*- coding: utf-8 -*-
"""The three predator-prey examples of the paper, at their published settings,
with the argument order (predator, prey) the original analyses used.
Expected output: examples/expected_output.txt. The MATLAB script
matlab/cd_run_examples.m prints the same numbers.

    python examples/run_examples.py [--plot]
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import causaldecomp as cd
except ImportError:                                    # run from a checkout without installing
    sys.path.insert(0, os.path.dirname(HERE))
    import causaldecomp as cd

CASES = [('DIDI', 'PARA', 'time_DIDIPARA', 0.35, 2, 'Didinium (predator) -> Paramecium (prey), Fig. 1f'),
         ('wolf', 'moose', 'time_WolfMoose', 0.30, 3, 'wolf -> moose, Isle Royale, Fig. 4b'),
         ('lynx', 'hare', 'year_LynxHare', 0.30, 2, 'lynx -> hare, Hudson Bay, Fig. 4c')]


def main(plot=False):
    print(f'causaldecomp {cd.__version__}, numba {"on" if cd.HAVE_NUMBA else "off"}')
    d = cd.load_ecosystem_data()
    for a, b, tname, r, k, label in CASES:
        s1, s2 = d[a], d[b]
        t0 = time.time()
        cm = cd.causal_decomposition(s1, s2, r, 1000)
        print(f'\n{label}\n  n = {len(s1)}, rnoise = {r:g}, nensemble = 1000   [{time.time() - t0:.1f} s]')
        print('  IMF   rel(1->2)  rel(2->1)  abs(1->2)  abs(2->1)  reading')
        for row in cd.direction(cm):
            print(f"  {row['imf']:3d}   {row['rel12']:8.4f}   {row['rel21']:8.4f}   "
                  f"{row['abs12']:8.4f}   {row['abs21']:8.4f}  {row['direction']}")
        print(f"  paper's IMF {k}: rel({a}->{b}) = {cm[k - 1, 0]:.4f}")
        if plot:
            import matplotlib; matplotlib.use('Agg')
            from causaldecomp.plotting import plot_causal_decomposition, plot_pairedimfs
            fig, _ = plot_causal_decomposition(s1, s2, r, 1000, imf=k, t=d[tname], cm=cm, labels=(a, b), title=label)
            out = os.path.join(HERE, f'{a}_{b}.png'); fig.savefig(out, dpi=130)
            fig2 = plot_pairedimfs(d[tname], s1, s2, r, 1000)
            out2 = os.path.join(HERE, f'{a}_{b}_imfs.png'); fig2.savefig(out2, dpi=130)
            print('  figures ->', os.path.basename(out), os.path.basename(out2))


if __name__ == '__main__':
    main(plot='--plot' in sys.argv)
