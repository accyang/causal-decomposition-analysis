# Causal decomposition analysis

Code for the causal decomposition method of

> Yang, A. C., Peng, C.-K. & Huang, N. E. Causal decomposition in the mutual causation system. *Nature Communications* **9**, 3378 (2018). https://www.nature.com/articles/s41467-018-05845-7

Web page of the tool: <https://precisionpsychiatry.org/tools/causal-decomposition/> (Laboratory of Precision Psychiatry, National Yang Ming Chiao Tung University and Taipei Veterans General Hospital)

**Version 2.0 runs in MATLAB and in Python, and the two give the same numbers.** The intrinsic mode functions that the Python package computes are identical to MATLAB's to the last bit; everything computed from them agrees to rounding (1e-13 or better). Each side can check this on your machine with one command.

中文說明：[README.zh-TW.md](README.zh-TW.md)

## What is new in 2.0

- **Python package** (`python/`, import name `causaldecomp`) with the same functions, argument order and outputs as the MATLAB toolbox. An optional GPU path is included.
- **MATLAB toolbox unpacked** in `matlab/`, ready to use. The files of version 1.0 are unchanged, byte for byte.
- **A sifter in plain MATLAB** (`cd_emd.m`). Version 1.0 needs a compiled file that exists only for Windows and 64-bit Linux. The plain version returns the same output as the compiled one, so the toolbox also runs where no compiled file exists.
- **One standard for both languages.** `cd_verify` (MATLAB) and `python -m causaldecomp --verify` (Python) compare your installation with the same reference file, which MATLAB wrote with the published code.
- **Small helpers in both languages:** read a causal matrix, apply the paper's noise-level rule, run the three predator–prey examples.

Version 2.0 changes how the code is packaged and checked. It does not change what the code computes: `causal_decomposition` returns the numbers of version 1.0.

## Layout

```
matlab/                           the MATLAB toolbox
  causal_decomposition.m            v1.0  causal matrix of a pair of series
  plot_pairedimfs.m                 v1.0  figure of the paired IMFs
  ecosystem_data.mat                v1.0  the three predator–prey data sets
  eemd/                             v1.0  eemd.m, compiled emd, phasefcimf.m, pscoherence.m, nvar.m
  cd_setup.m                        new   put the toolbox on the path
  cd_verify.m                       new   check this installation
  cd_run_examples.m                 new   the three examples of the paper
  cd_direction.m                    new   read a causal matrix
  cd_choose_noise_level.m           new   the paper's noise-level rule
  cd_emd.m                          new   the sifter in plain MATLAB
  cd_python.m                       new   call the Python package from MATLAB
  tools/                            new   rebuild the reference file, compare the two sifters
matlab_fallback/                  new   stand-ins that cd_setup adds only when something is missing
python/                           the Python package
  causaldecomp/                     engine, selection, plotting, command line, verification, GPU
  examples/, tests/, hpc/
ortho_and_sparability_tests/      v1.0  check_separability.m, check_ortho.m, check_IMF_separability.m, ratio1.m
Reply_To_Matters_Arising/         v1.0  code and data of the reply
causal_decomposition_20180901.zip v1.0  the toolbox as first published
Causal Decomposition Anlaysis Manual 0.9.pdf   the manual (method, tutorial, function reference)
```

## MATLAB

```matlab
run('<repository>/matlab/cd_setup.m')     % once per session; cd_setup('save') keeps it

load ecosystem_data
causal_matrix = causal_decomposition(DIDI, PARA, 0.35, 1000)
cd_direction(causal_matrix)               % the same matrix with a reading per IMF

cd_run_examples                           % the three predator–prey examples
cd_verify('quick')                        % check this installation (cd_verify for the full check)
```

`causal_matrix` has one row per paired IMF and four columns: relative causal strength from series 1 to series 2, relative strength from 2 to 1, absolute strength from 1 to 2, absolute strength from 2 to 1. The manual explains the method and the tutorial.

**Requirements.** The core function uses `hilbert` (Signal Processing Toolbox). The noise-level tests use `corr` (Statistics and Machine Learning Toolbox). If a toolbox is not installed, `cd_setup` adds a small stand-in for the missing function from `matlab_fallback/`; an installed toolbox is always preferred. Add the toolbox with `cd_setup`, not by adding the whole repository with its subfolders. The new `cd_*` functions need R2015a or later. Everything here was run on R2026a.

**Platforms without the compiled sifter** (macOS, MATLAB Online). `cd_setup` notices that `eemd/emd.<mexext>` is missing and uses `cd_emd` instead. It is about 10 to 40 times slower than the compiled file: about 20 seconds for the Didinium example, about a minute for a pair of 600 points. On such a platform, run `cd_verify('quick')` first. If a compiled file exists for your platform but does not load, `cd_setup('plain')` selects the plain sifter.

## Python

```
pip install ./python            # from a clone; needs Python 3.9 or later, NumPy, SciPy, Numba
python -m causaldecomp --verify --quick
```

```python
import causaldecomp as cd

d  = cd.load_ecosystem_data()                       # the variables of ecosystem_data.mat
cm = cd.causal_decomposition(d['DIDI'], d['PARA'], 0.35, 1000)
for row in cd.direction(cm):
    print(row['imf'], row['rel12'], row['direction'])
```

Command line:

```
python -m causaldecomp data.csv                      two columns: series 1, series 2
python -m causaldecomp data.csv --rnoise 0.35 --ne 1000 --plot fig.png --json out.json
python -m causaldecomp data.mat --vars DIDI PARA     variables of a .mat file
python -m causaldecomp data.csv --select             apply the paper's noise-level rule first
```

Numba compiles the sifter on first use (a few seconds, cached afterwards). Without Numba the package still runs, about 50 times slower. Matplotlib is needed only for figures.

**GPU (optional).** `causaldecomp.gpu` runs the ensemble on an NVIDIA GPU and returns the same bits as the CPU path. It needs a driver and NVRTC (`pip install nvidia-cuda-nvrtc-cu12`, a CUDA install, or PyTorch), no CUDA toolkit. Check it with `python -m causaldecomp.gpu --verify`. `python/hpc/` has a Slurm example for many pairs.

## The same call in both languages

| | MATLAB | Python (`import causaldecomp as cd`) |
|---|---|---|
| Example data | `load ecosystem_data` | `d = cd.load_ecosystem_data()` |
| Causal matrix | `causal_decomposition(s1, s2, 0.35, 1000)` | `cd.causal_decomposition(s1, s2, 0.35, 1000)` |
| Read the matrix | `cd_direction(cm)` | `cd.direction(cm)` |
| Ensemble EMD, modes in rows | `eemd(y, 0.35, 1000, 0)` | `cd.eemd(y, 0.35, 1000)` |
| EMD without noise | `eemd(y, 0, 1, 0)` | `cd.eemd(y, 0, 1)` |
| Separability over noise levels | `[r, sep] = check_separability(s1, s2)` | `r, sep = cd.check_separability(s1, s2)` |
| Leakage over noise levels | `[r, leak] = check_ortho(s1, s2)` | `r, leak = cd.check_ortho(s1, s2)` |
| Separability, one series | `check_IMF_separability(s, r, ne)` | `cd.check_IMF_separability(s, r, ne)` |
| Noise-level rule | `cd_choose_noise_level(s1, s2)` | `cd.choose_noise_level(s1, s2)` |
| Paired-IMF figure | `plot_pairedimfs(t, s1, s2, 0.35, 1000, [])` | `cd.plotting.plot_pairedimfs(t, s1, s2, 0.35, 1000)` |
| Check the installation | `cd_verify` | `python -m causaldecomp --verify` |
| The paper's examples | `cd_run_examples` | `python python/examples/run_examples.py` |

Argument order follows the paper: **series 1 first**, and a relative strength above 0.5 in the first column reads "series 1 drives series 2 at that time scale". In the ecological examples the predator is series 1.

From MATLAB you can also call the Python package directly: `cd_python('causal_decomposition', s1, s2, 0.35, 1000)`.

## How close the two are

| Stage | MATLAB against Python | How it is checked |
|---|---|---|
| Noise added by `eemd.m` (`randn('seed',1)`) | identical | 10,000,000 draws written by MATLAB |
| Every EMD mode | identical | 17 test series; 40 fresh random pairs |
| Every ensemble mode, any noise level and ensemble size | identical | same |
| Normalised variances | identical | 8 pairs |
| Phase coherence, causal matrix | within 1e-13 (typically 1e-15) | 8 pairs, the paper's 3 examples, 40 random pairs |
| Separability and leakage curves | about 1e-16 | the paper's 3 examples |
| Reading of each IMF (1→2, 2→1, none) | 60 of 60, and 243 of 243 on the random pairs | |

The last digits differ after the modes because NumPy's FFT and the C math library stand where MATLAB uses FFTW and its own library.

**What was run.** MATLAB R2026a on 64-bit Windows: `cd_verify` reports "identical to the last bit" with the compiled sifter and with the plain one; `cd_emd` equals the compiled sifter on 4,117 of 4,117 comparisons. Python 3.12 (NumPy 2.4, SciPy 1.18, Numba 0.65) on the same machine: full verification and all tests pass, CPU and GPU. Python 3.14 on Linux (glibc 2.43, without Numba): the noise equals MATLAB's on 400,000 of 400,000 draws, and the quick verification reports identical modes. macOS and other MATLAB releases were not tested; run the verification there, and read `help cd_verify` if the modes agree only to rounding. [VERIFICATION.md](VERIFICATION.md) has the full record.

## Worth knowing about the original code

These are properties of version 1.0. Version 2.0 reproduces them and does not change them.

- **The same noise on every call.** `eemd.m` resets the random seed each time it is called. Series 1, series 2 and every re-decomposition of the same length therefore receive the same noise realisation, and results are exactly repeatable. In Python, `causal_decomposition(..., noise_source=cd.independent_noise(seed))` or `cd.common_noise(seed)` runs the same procedure with other draws, to see how much a result depends on that one realisation; those results are no longer MATLAB's.
- **MATLAB's random generator is left in legacy mode.** After any call of `eemd`, `rand` and `randn` use the old seed-based generator. Call `rng default` afterwards if your own code draws random numbers. `cd_verify` and `cd_run_examples` restore the generator.
- **Records of even length.** The slowest one or two modes can hinge on a tie between the two centre samples that floating-point rounding decides. Both implementations resolve it as the compiled sifter does. A one-bit change of the noise level can still move those modes: MATLAB's `0.05:0.05:1` contains `0.35000000000000003`, not the literal `0.35`. Records of odd length are not affected.
- **`emd` is the toolbox's own function.** While the toolbox is on the path, its `emd` comes before the function of the same name in the Signal Processing Toolbox, which takes different arguments. This was already so in version 1.0.
- **The 0.05 floor.** When both absolute strengths at an IMF are below 0.05, the code moves both relative strengths towards 0.5. `cd_direction` and `cd.direction` mark such rows.
- **Noise level.** The Methods give a guideline: minimise the separability while separability and leakage stay below 0.05. `cd_choose_noise_level` applies that guideline as stated. On the paper's examples it returns 0.35 for Didinium–Paramecium, the value used there, and 1.00 for the other two pairs, where the paper uses 0.30.

Agreement between the two implementations shows that they compute the same thing. It says nothing about how a result should be interpreted for a given data set.

## Citation, licence, attribution

Please cite the paper above. `CITATION.cff` has the entry.

The toolbox is under the GNU General Public License, version 3 (`LICENSE`), as version 1.0 was. The ensemble EMD code (`eemd.m` and the compiled `emd`) is from the Research Center for Adaptive Data Analysis, National Central University, and carries its own notice: for educational and academic purposes only. See [NOTICE.md](NOTICE.md) for sources of code and data, and [CHANGELOG.md](CHANGELOG.md) for the history.
