# Verification record for version 2.0

What was run before release, on which system, and what it printed. Run the same commands on your own system; the results below are for the systems named.

## Systems

| | |
|---|---|
| MATLAB | R2026a Update 5, 64-bit Windows, with the Signal Processing and Statistics and Machine Learning toolboxes |
| Python on Windows | 3.12.10, NumPy 2.4.6, SciPy 1.18.0, Numba 0.65.1, Matplotlib 3.11.1; GPU: NVIDIA RTX 3080 |
| Python on Linux | 3.14.4, NumPy 2.4.6, SciPy 1.17.1, no Numba; glibc 2.43 (WSL2) |
| Not tested | macOS; other MATLAB releases; MATLAB on Linux |

## The reference file

`python/causaldecomp/fixtures/matlab_reference.mat` was written by `matlab/tools/cd_make_reference.m` with the version 1.0 code (compiled sifter). It holds 17 single series (EMD and ensemble EMD at noise level 0.35, 1000 members), 8 pairs (phase coherence, variances, causal matrix), the paper's three predator–prey pairs at their published noise levels (causal matrix, separability and leakage curves), the first 20,000 draws of the noise generator, and the IMFs of the Didinium series stored with the original analysis in 2014.

## MATLAB

| Command | Result |
|---|---|
| `cd_verify` (compiled sifter) | noise bit-identical; all 17 series, 8 pairs, 3 examples and 3 selection curves differ by 0; "IDENTICAL to the reference, to the last bit"; 28 s |
| `cd_setup('plain'); cd_verify` (plain-MATLAB sifter) | noise bit-identical; all 17 series, 8 pairs, 3 examples and 3 selection curves differ by 0; "IDENTICAL to the reference, to the last bit"; 658 s |
| `cd_setup('plain'); cd_verify('quick')` | all differences 0; "IDENTICAL to the reference, to the last bit"; 74 s |
| `cd_verify` with the stand-ins for `hilbert`, `corr`, `rms` forced ahead of the toolboxes | modes and causal matrices differ by 0; selection curves by at most 8.3e-17 (`corr` stand-in); "IDENTICAL at the IMF level" |
| `cd_compare_sifters` and the same comparison on fixture series and ensemble members | `cd_emd` equals the compiled `emd` on 4,117 of 4,117 outputs: 17 fixture series, 2,400 ensemble members, 1,500 random series of six kinds, 200 with other `numImf` and `maxSift` |
| Edge cases | 62 of 62 equal: lengths 2 to 12, constant and zero series, NaN and Inf values, plateaus, values near 1e-310 and 1e300, column input |
| Stand-in `hilbert` against the toolbox function | equal to the last bit for a column, a matrix, a row and an n-point transform |
| `cd_run_examples` | the numbers of `python/examples/expected_output.txt`; the Didinium–Paramecium matrix is the one printed in the manual |
| Path set the manual's way (`matlab/` with subfolders, no `cd_setup`) | works; no stand-in is on the path |
| Whole repository added with subfolders, then `cd_setup` | the stand-ins warn that they shadow toolbox functions; `cd_setup` removes them from the path |

## Python on Windows

| Command | Result |
|---|---|
| `python -m causaldecomp --verify` | noise: 20,000 draws bit-identical, and the SHA-256 of all 10,000,000 draws equals that of MATLAB's stream; EMD and ensemble modes of 17 series differ by 0; variances by 0; phase profiles by at most 7.8e-15; causal matrices by at most 8.4e-15; selection curves by at most 1.1e-16; same reading on 60 of 60 IMFs; 41 s |
| `python tests/test_exact.py`, `test_noise.py`, `test_packaging.py`, `test_gpu.py` | 10, 7, 4 and 4 tests pass |
| `python -m causaldecomp.gpu --verify` | ensemble modes of 17 series differ from MATLAB by 0; 8 causal matrices identical to the CPU engine |
| Wheel built, installed in a fresh environment, run from outside the source tree | `--verify --quick` passes; 21 CPU tests pass against the installed copy |

## Python on Linux

| Command | Result |
|---|---|
| Built-in noise generator against 400,000 draws written by MATLAB | 0 differ. With the C library's `log()` instead, 334 differ |
| `python3 -m causaldecomp --verify --quick` | noise bit-identical; EMD and ensemble modes of 7 series differ by 0; causal matrices by at most 1.1e-15; "IDENTICAL to the original MATLAB at the IMF level"; 430 s without Numba |
| `test_noise.py`, `test_packaging.py` | 7 and 4 tests pass (the ten-million-draw digest test needs Numba and is skipped) |

## MATLAB against Python on fresh data

Forty random pairs that neither implementation had seen, made in MATLAB: random walks, noisy sines with a lagged copy, autoregressive series, integer counts with ties; lengths 21 to 601 (28 of even length); noise levels 0.05 to 1.0; 20 to 200 ensemble members.

| Quantity | Largest difference |
|---|---|
| Ensemble modes | 0 |
| EMD modes | 0 |
| Causal matrix | 3.4e-14 |
| One-series separability | 1.4e-16 |
| Reading per IMF | the same on 243 of 243 |

`cd_python` (the Python engine called from MATLAB): causal matrix within 1.1e-15 of MATLAB's; `eemd` and `emd` equal to the last bit.

## The noise table

MATLAB wrote the first 10,000,000 draws of `randn('seed',1)`. A generator with a correctly rounded logarithm differs from them on 6,714 draws (0.067%), by 1 to 3 units in the last place. The table lists those draws. With it the package's stream equals MATLAB's on all 10,000,000.
