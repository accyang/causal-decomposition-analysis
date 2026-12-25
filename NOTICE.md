# Sources and attribution

**Method.** Yang, A. C., Peng, C.-K. & Huang, N. E. Causal decomposition in the mutual causation system. *Nature Communications* 9, 3378 (2018). `causal_decomposition.m`, `plot_pairedimfs.m`, `phasefcimf.m`, `pscoherence.m`, `nvar.m` and the functions in `ortho_and_sparability_tests/` are the files released with that paper (version 1.0). The Python functions of the same names are transcriptions of them.

**Ensemble EMD.** Wu, Z. & Huang, N. E. Ensemble empirical mode decomposition: a noise-assisted data analysis method. *Advances in Adaptive Data Analysis* 1, 1–41 (2009). `matlab/eemd/eemd.m` and the compiled `emd` files (`emd.mexw64`, `emd.mexw32`, `emd.mexa64`) are the fast EMD/EEMD code of the Research Center for Adaptive Data Analysis (RCADA), National Central University, Taiwan (2013; author Yung-Hung Wang):

> Wang, Y.-H., Yeh, C.-H., Young, H.-W. V., Hu, K. & Lo, M.-T. On the computational complexity of the empirical mode decomposition algorithm. *Physica A* 400, 159–167 (2014).

They were part of version 1.0 of this repository and are unchanged. The RCADA code is distributed "for educational and academic purposes only". Please respect that condition and cite the paper above when you use the decomposition. The Python function `eemd` is a transcription of `eemd.m`.

**The sifter outside the compiled files.** RCADA's `emd` ships as compiled files without source. `matlab/cd_emd.m`, `emd` in `python/causaldecomp/_engine.py` and the CUDA version in `python/causaldecomp/gpu.py` are independent implementations of the algorithm those files execute: strict extrema, the Wu–Huang modified linear extrapolation of the end points, not-a-knot cubic spline envelopes, a fixed number of sifts, the residue in the last column. They perform the same floating-point operations in the same order, so their output equals the compiled file's to the last bit. That order was established by examining the 64-bit Windows file and by comparing outputs. The implementations are checked against the compiled file's outputs by `cd_verify`, `cd_compare_sifters` and `python -m causaldecomp --verify`.

**Random numbers.** `eemd.m` selects MATLAB's legacy generator (`randn('seed',1)`). `matlab_legacy_randn` in the Python package reproduces that stream. It is an implementation of the public Park–Miller and Marsaglia polar constructions; no MathWorks code is included. `python/causaldecomp/fixtures/randn_seed1_exceptions.npz` lists the draws where MATLAB's logarithm rounds differently from the package's own, as found in 10,000,000 draws written by MATLAB R2026a.

**Reference outputs.** `python/causaldecomp/fixtures/matlab_reference.mat` was written by MATLAB R2026a (64-bit Windows) with the version 1.0 code of this repository, using `matlab/tools/cd_make_reference.m`. It also holds the IMFs of the Didinium series stored with the original analysis in 2014.

**Data.** `ecosystem_data.mat` holds the three data sets analysed in the paper. Didinium and Paramecium: Veilleux (1979), as digitised for the paper. Wolves and moose: Isle Royale National Park (Vucetich & Peterson). Lynx and hare: Hudson's Bay Company fur records. They are provided for reproducing the published figures.

**Licence.** The toolbox, including the Python package, is under the GNU General Public License, version 3 (see `LICENSE`), as version 1.0 was. The RCADA files remain under their own terms.
