#!/bin/bash
#SBATCH --job-name=forecast-stage-c
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_debug
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=stage-c-%j.out
#SBATCH --error=stage-c-%j.err
#SBATCH --no-requeue
set -euo pipefail
umask 077
ulimit -c 0
exec 3>&1 >/dev/null 2>&1
scratch=''
phase=preflight
finish() {
    local rc=$?
    trap - EXIT
    if [[ -n "$scratch" ]] && { [[ "$scratch" != "$base"/stage-c.?????????? || ! -O "$scratch" || -L "$scratch" ]] || ! rm -rf -- "$scratch"; }; then
        phase=cleanup
        rc=1
    fi
    if (( rc == 0 )); then
        echo 'Stage C complete' >&3
    else
        echo "Stage C failed during $phase" >&3
    fi
    exit "$rc"
}
trap finish EXIT
[[ $# == 3 && $1 == /* && -f $1 && -x $1 && $2 == /* && -r $2 ]]
[[ $3 =~ ^[0-9a-f]{64}$ && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
cd "${SLURM_SUBMIT_DIR:?}"
[[ $(stat -c %a .) == 700 && -O . && ! -e result ]]
sha256sum --check --strict --quiet SHA256SUMS
[[ $(sha256sum -- "$2" | cut -d" " -f1) == "$(cat INPUT_SHA256)" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
base=${SLURM_TMPDIR:-/tmp}
[[ $base == /* ]]
scratch=$(mktemp -d -- "$base/stage-c.XXXXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
output="$PWD/result"
cd source
phase=benchmark
srun --ntasks=1 timeout --kill-after=30s 18m "$1" -B -u -m stage_c_pack "$2" "$3" "$output" 3>&-
phase=verification
[[ -s "$output/timing.json" ]]
