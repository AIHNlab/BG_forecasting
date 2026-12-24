#!/bin/bash
# Offline only. Check directives and run a transformed copy against a synthetic CLI.
set -euo pipefail
umask 077
script="$(cd -- "$(dirname -- "$0")/.." && pwd)/control-cycle.sbatch"
bash -n "$script"
for directive in account=gratis partition=gpu qos=job_gratis gres=gpu:rtx4090:1 \
    ntasks=1 cpus-per-task=4 mem=24G time=07:00:00 signal=B:USR1@600 no-requeue; do
    grep -Fxq "#SBATCH --$directive" "$script"
done
! grep -q '^#SBATCH --array' "$script" || exit 1
grep -Fxq 'srun --ntasks=1 --kill-on-bad-exit=1 "$1" -B -u -m train_control \' "$script"
tmp=$(mktemp -d -- "${TMPDIR:-/tmp}/control-test.XXXXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cd -P -- "$tmp"
# Remove the step launcher before executing any copy. No Slurm commands.
sed 's/^srun --ntasks=1 --kill-on-bad-exit=1 //' "$script" > driver
if grep -Eq '\b(srun|sbatch|salloc|scancel|ssh)\b' driver; then exit 1; fi
mkdir source scratch
cat > source/train_control.py <<'PY'
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

print("PRIVATE_SENTINEL")
print("PRIVATE_SENTINEL", file=sys.stderr)
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
root = Path.cwd().parent
mode, alarms, seed = args["--mode"], args["--alarms"], args["--seed"]
arm = f"{mode}-{alarms}-s{seed}"
if args["--ablation"] != "none":
    arm += "-" + args["--ablation"]
assert len(sys.argv) == 21 and len(args) == 10
assert args["--pack"] == str(root / "pack")
assert args["--digest"] == "a"*64 and args["--input-digest"] == "b"*64
assert os.environ["PYTHONHASHSEED"] == seed and os.environ["OMP_NUM_THREADS"] == "1"
output = Path(args["--output"])
assert output == root / "arms" / arm
assert (output.parent / f".{arm}.lock").is_dir()
with (root / "calls").open("a") as f:
    print(arm, file=f)
checkpoint = output / "latest.pt"
if args["--start"] == "0":
    output.mkdir()
else:
    assert checkpoint.read_text() == args["--start"]
case = os.environ["CASE"]
if case == "failure":
    sys.exit(5)
if case != "missing":
    checkpoint.write_text(args["--until"])
progress = dict(mode=mode, update=int(args["--until"]), status="paused",
                package_sha256=sha256((root / "SHA256SUMS").read_bytes()).hexdigest())
if case in progress:
    progress[case] = "wrong"
(output / "progress.json").write_text(json.dumps(progress))
PY
printf 'fixture' > pack
sha256sum source/train_control.py > SHA256SUMS
sha256sum < pack | cut -d' ' -f1 > INPUT_SHA256
printf -v split '%064d' 0
inputs=${split//0/b}
split=${split//0/a}
py=$(command -v python3)
args=("$py" "$PWD/pack" "$split" "$inputs")
touch calls
run_case() {
    local expected=$1 rc=0
    shift
    env -i PATH=/usr/bin:/bin SLURM_JOB_ID=55 SLURM_SUBMIT_DIR="$PWD" SLURM_TMPDIR="$PWD/scratch" \
        CUDA_VISIBLE_DEVICES='' CASE="${CASE:-ok}" /bin/bash driver "$@" > log 2>&1 || rc=$?
    if grep -Fq PRIVATE_SENTINEL log || grep -Fq "$PWD" log; then exit 1; fi
    if [[ $expected == ok ]]; then
        [[ $rc == 0 ]]
        grep -q '^Completed arm=' log
    else
        [[ $rc != 0 ]]
        grep -q '^Stopped phase=' log
    fi
}
reject() {
    local before
    before=$(wc -l < calls)
    run_case reject "$@"
    [[ $(wc -l < calls) == "$before" ]]
}
for mode in full cgm; do
    reject "${args[@]}" "$mode" on 42 0 10
    reject "${args[@]}" "$mode" on 42 0 10 none
done
for bad in '' bad NONE ../no_metadata --ablation 'context_1d ' 'no_metadata/'; do
    reject "${args[@]}" full off 42 0 10 "$bad"
done
reject "${args[@]}" full off 42 0 10 none none
reject "${args[@]}" none on 42 0
reject "${args[@]}" bad off 42 0 1
reject "${args[@]}" full bad 43 0 1
reject "${args[@]}" full off 45 0 1
reject "${args[@]}" full off 42 01 2
reject "${args[@]}" full off 42 5 5
reject "${args[@]}" full off 42 0 1662501
reject "${args[@]}" full off 42 1 2
reject "$py" "$PWD/pack" bad "$inputs" full off 42 0 2
touch source/extra
reject "${args[@]}" full off 42 0 2
rm source/extra
ln -s train_control.py source/alias
reject "${args[@]}" full off 42 0 2
rm source/alias
printf 'changed' > pack
reject "${args[@]}" full off 42 0 2
printf 'fixture' > pack
mkdir arms/.full-off-s42.lock
reject "${args[@]}" full off 42 0 2
rmdir arms/.full-off-s42.lock
run_case ok "${args[@]}" full off 42 0 10
reject "${args[@]}" full off 42 0 10
run_case ok "${args[@]}" full off 42 10 1662500 none
run_case ok "${args[@]}" cgm on 43 0 1
run_case ok "${args[@]}" full on 44 0 1
run_case ok "${args[@]}" none on 42 0 1
[[ $(cat arms/full-off-s42/latest.pt) == 1662500 ]]
[[ -z $(find scratch -mindepth 1 -print -quit) ]]
CASE=missing run_case fail "${args[@]}" none off 42 0 1
CASE=update run_case fail "${args[@]}" none off 43 0 1
CASE=mode run_case fail "${args[@]}" none off 44 0 1
CASE=status run_case fail "${args[@]}" cgm off 43 0 1
CASE=package_sha256 run_case fail "${args[@]}" cgm off 44 0 1
CASE=failure run_case fail "${args[@]}" cgm on 43 1 2
[[ -d arms/.cgm-on-s43.lock && $(cat arms/cgm-on-s43/latest.pt) == 1 ]]
reject "${args[@]}" cgm on 43 1 2
for arm in no_diagnosis_treatment no_metadata no_missing_token no_channel_embedding context_1d; do
    run_case ok "${args[@]}" full on 42 0 10 "$arm"
    [[ $(cat "arms/full-on-s42-$arm/latest.pt") == 10 ]]
done
reject "${args[@]}" cgm on 42 10 11 context_1d
run_case ok "${args[@]}" cgm on 42 0 10 context_1d
reject "${args[@]}" cgm on 42 10 11 no_metadata
run_case ok "${args[@]}" cgm on 42 10 11 context_1d
reject "${args[@]}" full off 42 0 10 no_recorded_events
reject "${args[@]}" none on 42 0 10 no_recorded_events
reject "${args[@]}" none off 43 0 10 no_recorded_events
run_case ok "${args[@]}" none off 42 0 10 no_recorded_events
run_case ok "${args[@]}" none off 42 10 11 no_recorded_events
[[ $(cat arms/none-off-s42-no_recorded_events/latest.pt) == 11 ]]
[[ $(find attempts -name success | wc -l) == 14 ]]
echo "Offline control checks passed"
