#!/bin/bash
#SBATCH --job-name=forecast-matched
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=07:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --no-requeue
#SBATCH --output=matched-%j.out
#SBATCH --error=matched-%j.err
#SBATCH --open-mode=append
set -euo pipefail
umask 077
ulimit -c 0
exec 3>&1 >/dev/null 2>&1
phase=preflight
locked=0
active=0
step=''
scratch=''
attempt=''
finish() {
    local rc=$?
    trap - EXIT
    trap '' TERM INT USR1
    set +e
    # A live or uncertain step keeps both the reservation and its scratch.
    if (( ! active )); then
        if [[ -n $scratch ]]; then
            if [[ $scratch != "$base"/matched.?????????? || ! -O $scratch || -L $scratch ]] ||
               ! rm -rf -- "$scratch"; then
                rc=1
                phase=cleanup
            fi
        fi
        if (( locked )); then
            rmdir -- "$lock" || { rc=1; phase=unlock; }
        fi
    fi
    if (( rc == 0 )); then
        printf 'Completed arm=%s start=%s until=%s\n' "$mode" "$start" "$until" >&3
    else
        printf 'Stopped phase=%s reconcile_lock=%d\n' "$phase" "$active" >&3
    fi
    exit "$rc"
}
interrupt() {
    trap '' TERM INT USR1
    phase=interrupted
    if [[ -n $step ]]; then
        kill -TERM "$step" || :
        wait "$step" || :
    fi
    exit 124
}
trap finish EXIT
trap interrupt USR1 TERM INT

# Optional seventh positional argument: matched (default) or lstm.
[[ ( $# == 6 || $# == 7 ) && $1 == /* && -f $1 && -x $1 && $2 == /* && -f $2 && -r $2 ]]
[[ $3 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ ]]
[[ $5 =~ ^(0|[1-9][0-9]{0,6})$ && $6 =~ ^[1-9][0-9]{0,6}$ ]]
start=$5
until=$6
(( start < until && until <= 1662500 ))
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_JOB_ID:-} && -z ${SLURM_ARRAY_TASK_ID:-} ]]
readonly mode=${7-matched}
[[ $mode == matched || $mode == lstm ]]
[[ ${SLURM_SUBMIT_DIR:-} == /* ]]
cd -P -- "$SLURM_SUBMIT_DIR"
private_dir() {
    [[ -d $1 && ! -L $1 && -O $1 && $(stat -c %a -- "$1") == 700 ]]
}
private_dir .
mkdir -p -- arms attempts
private_dir arms
private_dir attempts
output="$PWD/arms/$mode"
lock="$PWD/arms/.$mode.lock"
phase=reservation
mkdir -- "$lock"
locked=1
attempt=$(mktemp -d -- "$PWD/attempts/$mode-$SLURM_JOB_ID.XXXXXXXXXX")
printf '%s %s\n' "$start" "$until" > "$attempt/bounds"
if (( start == 0 )); then
    [[ ! -e $output && ! -L $output ]]
else
    private_dir "$output"
    [[ -f $output/latest.pt && -s $output/latest.pt && ! -L $output/latest.pt ]]
fi

phase=integrity
export LC_ALL=C
[[ -d source && ! -L source && -f source/train_matched.py ]]
[[ -f SHA256SUMS && ! -L SHA256SUMS && -f INPUT_SHA256 && ! -L INPUT_SHA256 ]]
# Require a complete, source-only manifest, including the CLI. No symlinks.
find source ! -type d ! -type f -print -quit > "$attempt/nonregular"
[[ ! -s $attempt/nonregular ]]
find source -type f -print0 | xargs -0 -r sha256sum -- | sort > "$attempt/computed"
sort SHA256SUMS | cmp -s - "$attempt/computed"
rm -- "$attempt/computed" "$attempt/nonregular"
pack_hash=$(cat INPUT_SHA256)
[[ $pack_hash =~ ^[0-9a-f]{64}$ ]]
actual=$(sha256sum < "$2")
[[ ${actual%% *} == "$pack_hash" ]]

phase=environment
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH PYTHONHOME
base=${SLURM_TMPDIR:-/tmp}
[[ $base == /* ]]
scratch=$(mktemp -d -- "$base/matched.XXXXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
cd source
phase=training
active=1
srun --ntasks=1 --kill-on-bad-exit=1 "$1" -B -u -m train_matched \
    --pack "$2" --digest "$3" --input-digest "$4" \
    --architecture "$mode" --output "$output" --until "$until" --start "$start" 3>&- &
step=$!
wait "$step"
step=''
active=0
phase=verification
# The CLI must check the stored cursor and identity on entry and exit.
[[ -f $output/latest.pt && -s $output/latest.pt && ! -L $output/latest.pt ]]
private_dir "$output"
touch "$attempt/success"
