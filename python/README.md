# causaldecomp

*Causal decomposition in Python, identical to the published MATLAB code. Part of [causal-decomposition-analysis](https://github.com/accyang/causal-decomposition-analysis); the MATLAB toolbox is in `matlab/` of the same repository.*

A Python implementation of causal decomposition (Yang, Peng & Huang, *Nature Communications* 2018). Its ensemble empirical mode decomposition is **identical to the MATLAB code released with the paper, to the last bit**: the intrinsic mode functions are the same numbers MATLAB produces, sample by sample. Everything computed from them agrees with MATLAB to rounding. Every installation can check this against outputs written by MATLAB.

## Install and verify

Python 3.9 or later with NumPy, SciPy and Numba (Matplotlib for figures):

```
pip install .                              # in this folder
python -m causaldecomp --verify            # about 1 minute; --quick for the canonical data sets only
```

The verification recomputes, on your machine, what MATLAB R2026a computed with the published code, and prints the largest difference for every item. The expected result is `max|diff| 0.0e+00` for the noise, every EMD mode and every ensemble mode, and about 1e-15 for what is computed from them. If it says MISMATCH, do not use the installation to reproduce published numbers.

The first call compiles the sifter with Numba (a few seconds, cached afterwards). Without Numba the code runs, about 50 times slower.

## Use

```python
import causaldecomp as cd

d  = cd.load_ecosystem_data()                             # the data file of the MATLAB toolbox
cm = cd.causal_decomposition(d['DIDI'], d['PARA'], 0.35, 1000)   # rnoise, nensemble as in the paper
# cm is (numImf-1) x 4, exactly MATLAB's causal_matrix:
#   [rel 1->2, rel 2->1, abs 1->2, abs 2->1]  per paired IMF
for row in cd.direction(cm):
    print(row['imf'], row['rel12'], row['direction'])

imfs = cd.eemd(d['DIDI'], 0.35, 1000)     # (numImf, n): MATLAB eemd's orientation, residue last
```

```
python -m causaldecomp data.csv                         two columns: series 1, series 2
python -m causaldecomp data.csv --rnoise 0.35 --ne 1000 --plot fig.png --json out.json
python -m causaldecomp data.mat --vars DIDI PARA        variables of a .mat file
python -m causaldecomp data.csv --select                apply the paper's noise-level rule first
```

Argument order follows the paper: **series 1 first**, and `rel 1->2 > 0.5` reads "series 1 drives series 2 at that time scale". In the paper's ecological examples the predator is series 1. `examples/run_examples.py` runs the three predator–prey analyses at their published settings; `examples/expected_output.txt` is what it prints.

## GPU (optional)

```python
from causaldecomp import gpu
cms = gpu.causal_decomposition_batch(list_of_pairs, 0.35, 1000)   # many pairs per launch
```

```
python -m causaldecomp.gpu --verify      # every ensemble mode identical to MATLAB
python -m causaldecomp.gpu --bench 600   # timing against the CPU engine
```

Needs an NVIDIA driver and NVRTC (`pip install nvidia-cuda-nvrtc-cu12`, a CUDA install, or PyTorch); no CUDA toolkit. Same arithmetic in float64, no fused multiply-add, the ensemble summed in member order. Measured per pair at n = 190 / 600 / 2000 with 1000 members: RTX 3080 0.11 / 0.47 / 2.2 s; one NVIDIA H200 0.012 / 0.065 / 0.32 s; one CPU core 3.5 / 12.8 / 38.1 s. `hpc/` has a Slurm example.

## What "identical" means

| Stage | Agreement with MATLAB | Basis |
|---|---|---|
| The noise `eemd.m` adds (`randn('seed',1)`) | identical | 10,000,000 draws written by MATLAB |
| Every EMD mode (the compiled `emd`) | identical | same floating-point operations in the same order |
| Every ensemble mode, any noise level and ensemble size | identical | 17 series; 40 fresh random pairs |
| `mean`, `std`, normalised variances | identical | MATLAB's summation order reproduced |
| Phase coherence, causal matrix | within 1e-13 | NumPy's FFT and C `exp`/`atan2` replace FFTW and MATLAB's library |
| Separability and leakage curves | about 1e-16 | the noise grid uses MATLAB's colon arithmetic |

The published configuration is supported: modified linear extrapolation of the end points, not-a-knot splines, Gaussian noise, seed 1, any noise level, ensemble size, number of IMFs and number of sifts. The other options of the compiled sifter (other splines and boundaries, uniform noise, other seeds, CEEMD) are not implemented; the paper's code never used them.

**The noise is the same on every platform.** MATLAB's legacy generator calls `log()`, and C libraries round it differently in about one draw in a thousand. The package computes the logarithm in double-double arithmetic and takes the draws where MATLAB rounds the other way from a table, so the stream is MATLAB's on Windows, Linux and macOS for up to 10,000,000 draws (n × nensemble). Beyond that the platform's `log()` is used; set `CAUSALDECOMP_NOISE_STREAM` to a `.npy` file of MATLAB's draws if you need exact reproduction there on Linux or macOS.

Two properties of the original code that the package reproduces:

- `eemd.m` resets its random seed on every call, so the same noise realisation is added to series 1, to series 2 and to every re-decomposition. `causal_decomposition(..., noise_source=cd.common_noise(seed))` or `cd.independent_noise(seed)` runs the same procedure with other draws; those results are no longer MATLAB's.
- On records of even length the slowest one or two modes can hinge on a tie at the centre of the record that rounding decides. The package resolves it as the compiled sifter does. Records of odd length are not affected.

Agreement with MATLAB shows that the package computes the same thing as the published code. It says nothing about how a result should be interpreted for a given data set.

## Citation and licence

Yang, A. C., Peng, C.-K. & Huang, N. E. Causal decomposition in the mutual causation system. *Nat. Commun.* 9, 3378 (2018). For the ensemble EMD, Wu & Huang (2009) and Wang et al. (2014); see NOTICE.md. GNU General Public License, version 3 (LICENSE).
