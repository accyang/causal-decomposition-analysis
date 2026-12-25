#!/bin/bash
# Slurm job: one node, 8 GPUs, one process per GPU. Fill in the two <...>
# fields and adjust the counts to your cluster.
#SBATCH -J causaldecomp
#SBATCH -A <PROJECT_ID>
#SBATCH -p <GPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source "$HOME/venvs/causaldecomp/bin/activate"     # created as in hpc/README.md
# module load <cuda>      # only if NVRTC is not installed with pip (see README.md)

PAIRS=${1:?usage: sbatch slurm_job.sh pairs.npz out_dir}
OUT=${2:?usage: sbatch slurm_job.sh pairs.npz out_dir}
mkdir -p logs "$OUT"

# refuse to compute on a GPU / driver / NVRTC combination that does not reproduce MATLAB
srun --ntasks=1 --gpus-per-task=1 python -m causaldecomp.gpu --verify --quick

srun python "$(dirname "$0")/run_pairs.py" "$PAIRS" "$OUT" --rnoise 0.35 --ne 1000
