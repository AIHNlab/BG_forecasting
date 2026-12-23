#!/bin/bash
#SBATCH --job-name=forecast-synthetic
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_debug
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=synthetic-%j.out
#SBATCH --error=synthetic-%j.err
#SBATCH --no-requeue
set -euo pipefail
umask 077
test "$#" = 1 && test -x "$1" || exit 2
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum -c --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
cd source
srun --ntasks=1 "$1" -B -u -m trainers.native_pilot
