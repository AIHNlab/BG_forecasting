#!/bin/bash
#SBATCH --job-name=forecast-timexer-pilot
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=timexer-pilot-%j.out
#SBATCH --error=timexer-pilot-%j.err
#SBATCH --no-requeue
set -euo pipefail
umask 077
ulimit -c 0
exec 3>&1 >/dev/null 2>&1
phase=preflight
scratch=''
finish() {
    local rc=$?
    trap - EXIT
    if [[ -n "$scratch" ]]; then
        if [[ "$scratch" != "$base"/timexer-pilot.?????????? || ! -O "$scratch" || -L "$scratch" ]] ||
           ! rm -rf -- "$scratch"; then
            phase=cleanup
            rc=1
        fi
    fi
    if (( rc == 0 )); then
        echo "TimeXer pilot complete" >&3
    else
        echo "TimeXer pilot failed during $phase" >&3
    fi
    exit "$rc"
}
trap finish EXIT
# Interpreter, development pack, split digest, input digest, sample size, SHA-256 of SHA256SUMS.
[[ $# == 6 && $1 == /* && -f $1 && -x $1 && $2 == /* && -f $2 && -r $2 && ! -L $2 ]]
[[ $3 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ && $5 =~ ^[1-9][0-9]*$ && $6 =~ ^[0-9a-f]{64}$ ]]
[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && -z ${SLURM_ARRAY_JOB_ID:-} && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ ${SLURM_RESTART_COUNT:-0} == 0 && ${SLURM_JOB_ACCOUNT:-} == gratis && ${SLURM_JOB_QOS:-} == job_gratis ]]
[[ ${SLURM_JOB_PARTITION:-} == gpu && ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_NTASKS:-} == 1 ]]
[[ ${SLURM_CPUS_PER_TASK:-} == 2 && ${SLURM_MEM_PER_NODE:-} == 16384 && ${SLURM_GPUS_ON_NODE:-} == 1 ]]
[[ ${SLURM_SUBMIT_DIR:-} == /* ]]
cd -P -- "$SLURM_SUBMIT_DIR"
[[ $PWD == "$SLURM_SUBMIT_DIR" && $(stat -c %a .) == 700 && -O . ]]
output="$PWD/result-timexer"
[[ ! -e $output && ! -L $output ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH PYTHONHOME
base=${SLURM_TMPDIR:-/tmp}
[[ $base == /* && -d $base && $(realpath -e -- "$base") == "$base" && $base != "$PWD" && $base != "$PWD"/* ]]
scratch=$(mktemp -d -- "$base/timexer-pilot.XXXXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
phase=integrity
export LC_ALL=C
[[ -d source && ! -L source && -f source/timexer_pilot.py && -f source/architectures/timexer.py ]]
[[ -f SHA256SUMS && ! -L SHA256SUMS && -f INPUT_SHA256 && ! -L INPUT_SHA256 ]]
manifest=$(sha256sum < SHA256SUMS)
[[ ${manifest%% *} == "$6" && $(cat INPUT_SHA256) =~ ^[0-9a-f]{64}$ ]]
find source ! -type f ! -type d -print -quit > "$scratch/nonregular"
[[ ! -s $scratch/nonregular ]]
find source -type f -print0 | xargs -0 -r sha256sum -- | sort > "$scratch/computed"
sort SHA256SUMS | cmp -s - "$scratch/computed"
# The CLI hashes the opened pack before decoding from the same file descriptor.
cd source
phase=benchmark
srun --ntasks=1 --kill-on-bad-exit=1 timeout --kill-after=20s 510s "$1" -B -u -m timexer_pilot \
    --architecture timexer --pack "$2" --digest "$3" --input-digest "$4" \
    --expected-sample-size "$5" --package-sha256 "$6" --output "$output" 3>&-
phase=verification
[[ -d $output && ! -L $output && -O $output && $(stat -c %a "$output") == 700 ]]
[[ -s $output/timing.json && -f $output/timing.json && ! -L $output/timing.json ]]
[[ -z $(find "$output" -mindepth 1 ! -name timing.json -print -quit) ]]
"$1" -B - "$output/timing.json" "$5" 3>&- <<'PYTHON'
import json
import sys
from timexer_pilot import check_timing
with open(sys.argv[1], encoding="utf-8") as stream:
    check_timing(json.load(stream), int(sys.argv[2]))
PYTHON
