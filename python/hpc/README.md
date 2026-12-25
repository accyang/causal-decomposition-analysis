# Many pairs on a GPU cluster

`causaldecomp.gpu` runs the published method on NVIDIA GPUs and returns the same ensemble modes as MATLAB, to the last bit. This folder has a driver for large jobs (`run_pairs.py`) and a Slurm example (`slurm_job.sh`).

## Setup

```bash
python3 -m venv $HOME/venvs/causaldecomp
source $HOME/venvs/causaldecomp/bin/activate
pip install numpy scipy numba nvidia-cuda-nvrtc-cu12
pip install /path/to/causal-decomposition-analysis/python
python -m causaldecomp --verify --quick            # CPU path against MATLAB
python -m causaldecomp.gpu --verify                # on a GPU node, about 40 s
```

No CUDA toolkit is needed. The kernels are compiled at run time by NVRTC, which is looked for in `$CAUSALDECOMP_NVRTC`, a loaded CUDA module (`$CUDA_HOME`), the `nvidia-cuda-nvrtc-cu12` package, and PyTorch's copy, in that order.

## Running

1. Write the pairs to `.npz` files, one file per record length:
   ```python
   np.savez('pairs_n600.npz', a=A, b=B, id=ids)   # A, B: (P, n); pair p = (A[p], B[p]), series 1 first
   ```
2. Submit (one node, 8 GPUs, one process per GPU):
   ```bash
   sbatch hpc/slurm_job.sh pairs_n600.npz out/pairs_n600
   ```
3. Each GPU writes `out/.../shard_<k>.npz` with `id` and `cm` (P_k, numImf−1, 4), MATLAB's causal matrix for every pair.

Shards are saved after every chunk of pairs. A job stopped by the time limit resumes where it stopped when it is submitted again with the same arguments. `run_pairs.py` also takes `--shard` and `--nshards` explicitly, for Slurm arrays.

```python
from causaldecomp import gpu
cms  = gpu.causal_decomposition_batch(list_of_pairs, 0.35, 1000)   # list of (numImf-1, 4)
imfs = gpu.eemd_batch(list_of_series, 0.35, 1000)                   # (B, numImf, n)
```

## Speed

Measured with 1000 ensemble members, noise level 0.35:

| n | one CPU core | RTX 3080, per pair | one H200, per pair |
|---|---|---|---|
| 190 | 3.5 s | 0.11 s | 0.012 s |
| 600 | 12.8 s | 0.47 s | 0.065 s |
| 2000 | 38.1 s | 2.2 s | 0.32 s |

Two to four CPU cores per GPU are enough for the work that stays on the CPU (Hilbert phases, coherence).

## How the bits are kept, and why to re-check

- **Same operations, same order:** the sifter is the CPU engine's, in float64.
- **No fused multiply–add:** compiled with `--fmad=false`; the generated code is checked to contain none.
- **Ordered ensemble sum:** members are summed in order 0 … ne−1, as `eemd.m` loops, never as a tree.
- **On the CPU:** the noise, MATLAB's `std`, and everything after the ensemble.

A different NVRTC or driver could change code generation. `slurm_job.sh` therefore runs `--verify --quick` before computing and stops on any mismatch.

The noise is MATLAB's on every platform for up to 10,000,000 draws (n × nensemble). Beyond that, on Linux, set `CAUSALDECOMP_NOISE_STREAM` to a `.npy` file of MATLAB's draws; `--verify` prints which source is in use.
