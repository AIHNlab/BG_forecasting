#!/bin/bash
#SBATCH --job-name=forecast-matched-pilot
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=matched-pilot-%j.out
#SBATCH --error=matched-pilot-%j.err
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
    if [[ -n "$scratch" ]] && { [[ "$scratch" != "$base"/matched-pilot.?????????? || ! -O "$scratch" || -L "$scratch" ]] || ! rm -rf -- "$scratch"; }; then
        phase=cleanup
        rc=1
    fi
    if (( rc == 0 )); then
        echo "$label pilot complete" >&3
    else
        echo "${label:-Matched} pilot failed during $phase" >&3
    fi
    exit "$rc"
}
trap finish EXIT
# Argument 5 is the expected sample size. Argument 6 is matched (default) or lstm.
[[ ( $# == 5 || $# == 6 ) && $1 == /* && -f $1 && -x $1 && $2 == /* && -r $2 ]]
[[ $3 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
[[ $5 =~ ^[1-9][0-9]*$ ]]
readonly mode=${6-matched}
case "$mode" in
    matched) result=result; label=Matched ;;
    lstm) result=result-lstm; label=LSTM ;;
    *) exit 1 ;;
esac
cd -P -- "${SLURM_SUBMIT_DIR:?}"
[[ $(stat -c %a .) == 700 && -O . && ! -e $result && ! -L $result ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH PYTHONHOME
base=${SLURM_TMPDIR:-/tmp}
[[ $base == /* ]]
scratch=$(mktemp -d -- "$base/matched-pilot.XXXXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
phase=integrity
export LC_ALL=C
[[ -d source && ! -L source && -f source/matched_pilot.py ]]
[[ -f SHA256SUMS && ! -L SHA256SUMS && -f INPUT_SHA256 && ! -L INPUT_SHA256 ]]
find source ! -type f ! -type d -print -quit > "$scratch/nonregular"
[[ ! -s $scratch/nonregular ]]
find source -type f -print0 | xargs -0 -r sha256sum -- | sort > "$scratch/computed"
sort SHA256SUMS | cmp -s - "$scratch/computed"
# The CLI verifies INPUT_SHA256 on the same file descriptor used by read_pack.
output="$PWD/$result"
cd source
phase=benchmark
srun --ntasks=1 timeout --kill-after=30s 18m "$1" -B -u -m matched_pilot --pack "$2" --digest "$3" --input-digest "$4" --expected-sample-size "$5" --architecture "$mode" --output "$output" 3>&-
phase=verification
[[ -s "$output/timing.json" ]]
