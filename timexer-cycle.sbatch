#!/bin/bash
#SBATCH --job-name=forecast-timexer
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
#SBATCH --output=timexer-%j.out
#SBATCH --error=timexer-%j.err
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
            if [[ $scratch != "$base"/timexer.?????????? || ! -O $scratch || -L $scratch ]] ||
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

# Absolute Python, pack, split, ordered inputs, start, until, manifest, pack hash,
# and (only for a continuation) the independently retained snapshot hash.
[[ $# == 8 || $# == 9 ]]
[[ $1 == /* && -f $1 && -x $1 && $2 == /* && -f $2 && -r $2 && ! -L $2 ]]
for pin in "$3" "$4" "$7" "$8"; do [[ $pin =~ ^[0-9a-f]{64}$ ]]; done
[[ $5 =~ ^(0|[1-9][0-9]{0,6})$ && $6 =~ ^[1-9][0-9]{0,6}$ ]]
readonly start=$5 until=$6 mode=timexer
(( start < until && until <= 1662500 ))
resume=()
if (( start )); then
    [[ $# == 9 && ${9:-} =~ ^[0-9a-f]{64}$ ]]
    resume=(--resume-sha256 "$9")
else
    [[ $# == 8 ]]
fi
[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && -z ${SLURM_ARRAY_JOB_ID:-} && -z ${SLURM_ARRAY_TASK_ID:-} ]]
[[ ${SLURM_RESTART_COUNT-0} == 0 && ${SLURM_JOB_ACCOUNT:-} == gratis && ${SLURM_JOB_QOS:-} == job_gratis ]]
[[ ${SLURM_JOB_PARTITION:-} == gpu && ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_NTASKS:-} == 1 ]]
[[ ${SLURM_CPUS_PER_TASK:-} == 2 && ${SLURM_MEM_PER_NODE:-} == 16384 && ${SLURM_GPUS_ON_NODE:-} == 1 ]]
# The allocated ID and the CUDA-visible index can differ under device isolation.
for key in CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS SLURM_STEP_GPUS; do
    if [[ $key == CUDA_VISIBLE_DEVICES || -v $key ]]; then
        [[ ${!key-} =~ ^([0-9]+|GPU-[0-9A-Fa-f-]+)$ ]]
    fi
done
[[ ${SLURM_SUBMIT_DIR:-} == /* && $(pwd -P) == "$SLURM_SUBMIT_DIR" ]]
cd -P -- "$SLURM_SUBMIT_DIR"
[[ $PWD == "$SLURM_SUBMIT_DIR" && $(realpath -e -- "$2") == "$2" && $2 != "$PWD"/source/* ]]
base=${SLURM_TMPDIR:-/tmp}
[[ $base == /* && -d $base && $(realpath -e -- "$base") == "$base" && $base != "$PWD" && $base != "$PWD"/* ]]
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
[[ -d source && ! -L source && -f source/train_timexer.py && -f source/architectures/timexer.py ]]
[[ -f SHA256SUMS && ! -L SHA256SUMS && -f INPUT_SHA256 && ! -L INPUT_SHA256 ]]
# Require a complete, source-only manifest, including the CLI. No symlinks.
find source ! -type d ! -type f -print -quit > "$attempt/nonregular"
[[ ! -s $attempt/nonregular ]]
find source -type f -print0 | xargs -0 -r sha256sum -- | sort > "$attempt/computed"
sort SHA256SUMS | cmp -s - "$attempt/computed"
rm -- "$attempt/computed" "$attempt/nonregular"
manifest_hash=$(sha256sum < SHA256SUMS)
[[ ${manifest_hash%% *} == "$7" ]]
pack_hash=$(cat INPUT_SHA256)
[[ $pack_hash == "$8" ]]
[[ $pack_hash =~ ^[0-9a-f]{64}$ ]]
actual=$(sha256sum < "$2")
[[ ${actual%% *} == "$pack_hash" ]]

snapshot() (
    cd -- "$output"
    files=(latest.pt progress.json)
    if [[ -e best.pt || -L best.pt ]]; then files+=(best.pt); fi
    for f in "${files[@]}"; do [[ -f $f && -O $f && -s $f && ! -L $f ]] || exit 1; done
    sha256sum -- "${files[@]}" | sha256sum | cut -d' ' -f1
)
if (( start )); then
    prior=$(snapshot)
    [[ $prior == "$9" ]]
fi

phase=environment
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH PYTHONHOME
scratch=$(mktemp -d -- "$base/timexer.XXXXXXXXXX")
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
cd source
phase=training
active=1
srun --ntasks=1 --kill-on-bad-exit=1 "$1" -B -u -m train_timexer \
    --pack "$2" --digest "$3" --input-digest "$4" \
    --architecture timexer --output "$output" --until "$until" --start "$start" \
    --package-sha256 "$7" --pack-sha256 "$8" "${resume[@]}" 3>&- > "$attempt/result.json" &
step=$!
wait "$step"
step=''
active=0
phase=verification
private_dir "$output"
pin=$(snapshot)
"$1" -I -S -B - "$attempt/result.json" "$start" "$until" "$pin" <<'PYTHON'
import json
import sys

path, start, until, pin = sys.argv[1:]
end = int(until)
with open(path, encoding="utf-8") as stream:
    report = json.load(stream)
if report != dict(architecture="timexer", start=int(start), update=end, snapshot_sha256=pin,
                  validations=end // 83129 + int(end == 1662500)):
    sys.exit(1)
PYTHON
touch "$attempt/success"
