# Changelog

## 2.0.0

MATLAB and Python in one repository, checked against one reference.

**Unchanged.** Every file of version 1.0 (`causal_decomposition_20180901.zip`, the manual, `ortho_and_sparability_tests/`, `Reply_To_Matters_Arising/`, `LICENSE`) is still here, byte for byte. `causal_decomposition` returns the numbers of version 1.0.

**MATLAB**

- `matlab/` holds the toolbox unpacked from the zip, with the same files.
- `cd_setup` puts the toolbox on the path, chooses the sifter for the platform, adds stand-ins for `hilbert`, `corr` and `rms` only when they are not installed, and warns when another copy of a core function is ahead on the path.
- `cd_emd` is the sifter in plain MATLAB. Its output equals the compiled `emd` to the last bit (4,117 of 4,117 comparisons on R2026a). The toolbox therefore runs on platforms that have no compiled file.
- `cd_verify` compares the installation with the reference outputs.
- `cd_run_examples`, `cd_direction` and `cd_choose_noise_level` run the paper's examples, read a causal matrix and apply the paper's noise-level rule.
- `cd_python` calls the Python package from MATLAB.
- `tools/cd_make_reference` rebuilds the reference file; `tools/cd_compare_sifters` compares the two sifters on random series.

**Python** (`python/`, import name `causaldecomp`; earlier versions 1.0.0 to 1.1.1 were distributed separately)

- The package now lives in this repository and takes its version number.
- One reference file, `fixtures/matlab_reference.mat`, replaces the three `.npz` fixtures. MATLAB wrote it with the code of this repository, and `cd_verify` reads the same file. Its numbers equal the earlier fixtures on all 101 arrays they share.
- The noise is now the same on every platform. The generator needs `log()`, which the C library of Linux rounds differently from MATLAB in about one draw in a thousand. The package computes it in double-double arithmetic and takes the 6,714 draws (of the first 10,000,000) where MATLAB rounds the other way from a table. The environment variable `CAUSALDECOMP_NOISE_STREAM` is still honoured and is now needed only beyond 10,000,000 draws (n × nensemble) on Linux or macOS.
- `check_ortho` uses the grid `0.05:0.05:1` of the function in this repository (earlier: `0:0.05:1`). New: `check_IMF_separability`.
- New: `load_ecosystem_data`, `plotting.plot_pairedimfs`, `noise_exact`.
- The examples read `ecosystem_data.mat`, the data file of the MATLAB toolbox.
- The licence is GPL-3.0, as for the rest of the repository (earlier Python versions: MIT).
- The engine's arithmetic is unchanged: sifter, ensemble loop, summation order, phase layer.

## Python package before 2.0

- **1.1.1** Full `--verify` works from a wheel install: the example series ship inside the package.
- **1.1.0** `causaldecomp.gpu`, a CUDA path compiled at run time, identical to MATLAB at the IMF level. `CAUSALDECOMP_NOISE_STREAM` for Linux.
- **1.0.0** First version. Engine identical to the published MATLAB code at the IMF level; noise-level rule, plotting, command line, `--verify`.

## 1.0 (2018)

The MATLAB toolbox released with the paper (`causal_decomposition_20180901.zip`). 20180901: `nvar.m` added. Later additions to the repository: `ortho_and_sparability_tests/` and `Reply_To_Matters_Arising/`.
