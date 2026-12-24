#!/bin/bash
#SBATCH --job-name=forecast-control
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=07:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --no-requeue
#SBATCH --output=control-%j.out
#SBATCH --error=control-%j.err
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
            if [[ $scratch != "$base"/control.?????????? || ! -O $scratch || -L $scratch ]] ||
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
        printf 'Completed arm=%s start=%s until=%s\n' "$arm" "$start" "$until" >&3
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

# A separate H100 allocation can override the resource directives at submission.
[[ $# == 9 || $# == 10 ]]
[[ $1 == /* && -f $1 && -x $1 && $2 == /* && -f $2 && -r $2 && ! -L $2 ]]
[[ $3 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ ]]
[[ $5 =~ ^(full|cgm|none)$ && $6 =~ ^(on|off)$ && $7 =~ ^(42|43|44)$ ]]
readonly mode=$5 alarms=$6 seed=$7
# Optional tenth argument follows the existing start and until bounds.
readonly ablation=${10-none}
[[ $ablation =~ ^(none|no_diagnosis_treatment|no_metadata|no_missing_token|no_channel_embedding|context_1d|no_recorded_events)$ ]]
[[ $ablation != no_recorded_events || $mode-$alarms-$seed == none-off-42 ]]
arm="$mode-$alarms-s$seed"
if [[ $ablation != none ]]; then arm+="-$ablation"; fi
readonly arm
[[ $arm != full-on-s42 && $arm != cgm-on-s42 ]]
[[ $8 =~ ^(0|[1-9][0-9]{0,6})$ && $9 =~ ^[1-9][0-9]{0,6}$ ]]
readonly start=$8 until=$9
(( start < until && until <= 1662500 ))
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -z ${SLURM_ARRAY_JOB_ID:-} && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ ${SLURM_SUBMIT_DIR:-} == /* ]]
cd -P -- "$SLURM_SUBMIT_DIR"
private_dir() {
    [[ -d $1 && ! -L $1 && -O $1 && $(stat -c %a -- "$1") == 700 ]]
}
private_dir .
mkdir -p -- arms attempts
private_dir arms
private_dir attempts
output="$PWD/arms/$arm"
lock="$PWD/arms/.$arm.lock"
phase=reservation
mkdir -- "$lock"
locked=1
attempt=$(mktemp -d -- "$PWD/attempts/$arm-$SLURM_JOB_ID.XXXXXXXXXX")
printf '%s %s\n' "$start" "$until" > "$attempt/bounds"
if (( start == 0 )); then
    [[ ! -e $output && ! -L $output ]]
else
    private_dir "$output"
    [[ -f $output/latest.pt && -s $output/latest.pt && ! -L $output/latest.pt ]]
fi

phase=integrity
export LC_ALL=C
[[ -d source && ! -L source && -f source/train_control.py ]]
[[ -f SHA256SUMS && ! -L SHA256SUMS && -f INPUT_SHA256 && ! -L INPUT_SHA256 ]]
# Require a complete, source-only manifest, including the CLI. No symlinks.
find source ! -type d ! -type f -print -quit > "$attempt/nonregular"
[[ ! -s $attempt/nonregular ]]
find source -type f -print0 | xargs -0 -r sha256sum -- | sort > "$attempt/computed"
sort SHA256SUMS | cmp -s - "$attempt/computed"
rm -- "$attempt/computed" "$attempt/nonregular"
manifest_hash=$(sha256sum < SHA256SUMS)
manifest_hash=${manifest_hash%% *}
pack_hash=$(cat INPUT_SHA256)
[[ $pack_hash =~ ^[0-9a-f]{64}$ ]]
actual=$(sha256sum < "$2")
[[ ${actual%% *} == "$pack_hash" ]]

phase=environment
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED="$seed" CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH PYTHONHOME
base=${SLURM_TMPDIR:-/tmp}
[[ $base == /* ]]
scratch=$(mktemp -d -- "$base/control.XXXXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
cd source
phase=training
active=1
srun --ntasks=1 --kill-on-bad-exit=1 "$1" -B -u -m train_control \
    --pack "$2" --digest "$3" --input-digest "$4" \
    --mode "$mode" --alarms "$alarms" --seed "$seed" --ablation "$ablation" \
    --output "$output" --until "$until" --start "$start" 3>&- &
step=$!
wait "$step"
step=''
active=0
phase=verification
# The CLI must check the stored cursor and identity on entry and exit.
[[ -f $output/latest.pt && -s $output/latest.pt && ! -L $output/latest.pt ]]
private_dir "$output"
# Progress corroborates completion. Only the CLI can validate latest.pt for resume.
[[ -f $output/progress.json && -s $output/progress.json && ! -L $output/progress.json ]]
"$1" -I -S -B - "$output/progress.json" "$mode" "$until" "$manifest_hash" 3>&- <<'PYTHON'
import json
import sys

path, mode, until, identity = sys.argv[1:]
with open(path, encoding="utf-8") as stream:
    progress = json.load(stream)
if (progress["mode"] != mode or type(progress["update"]) is not int
        or progress["update"] != int(until) or progress["status"] != "paused"
        or progress["package_sha256"] != identity):
    sys.exit(1)
PYTHON
touch "$attempt/success"
