#!/bin/bash
# Offline only. Replace the entire step launcher with a local, inert CLI fixture.
set -euo pipefail
umask 077
script="$(cd -- "$(dirname -- "$0")/.." && pwd)/timexer-cycle.sbatch"
bash -n "$script"
for flag in account=gratis partition=gpu qos=job_gratis gres=gpu:h100:1 nodes=1 ntasks=1 \
            cpus-per-task=2 mem=16G time=07:00:00 signal=B:USR1@600 no-requeue; do
    grep -Fxq "#SBATCH --$flag" "$script"
done
tmp=$(mktemp -d -- "${TMPDIR:-/tmp}/timexer-test.XXXXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/attempt" "$tmp/scratch"
cd -P -- "$tmp/attempt"
sed 's/^srun --ntasks=1 --kill-on-bad-exit=1 //' "$script" > offline
if grep -Eq '\b(srun|sbatch|salloc|scancel|ssh)\b|^#SBATCH --array' offline; then exit 1; fi
mkdir -p source/architectures
touch source/architectures/timexer.py
cat > source/train_timexer.py <<'PY'
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

print("PRIVATE_SENTINEL", file=sys.stderr)
a = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
root = Path.cwd().parent
out = root/"arms/timexer"
assert Path(a["--output"]) == out and a["--architecture"] == "timexer"
assert Path(a["--pack"]) == root/"pack" and (root/"arms/.timexer.lock").is_dir()
assert os.environ["PYTHONHASHSEED"] == "42" and os.environ["OMP_NUM_THREADS"] == "1"
assert sys.dont_write_bytecode
assert a["--digest"] == "a"*64 and a["--input-digest"] == "b"*64
assert a["--pack-sha256"] == (root/"INPUT_SHA256").read_text().strip()
assert a["--package-sha256"] == sha256((root/"SHA256SUMS").read_bytes()).hexdigest()
start,end = int(a["--start"]),int(a["--until"])
assert ("--resume-sha256" in a) == bool(start)
if start:
    assert (out/"latest.pt").read_text() == str(start)
else:
    out.mkdir()
with (root/"calls").open("a") as stream:
    print("called",file=stream)
case = os.environ["CASE"]
if case == "fail":
    sys.exit(1)
(out/"latest.pt").write_text(str(end))
(out/"progress.json").write_text("{}")
files = ["latest.pt","progress.json"]
if end >= 83129:
    (out/"best.pt").write_text("synthetic")
    files.append("best.pt")
raw = "".join(f"{sha256((out/p).read_bytes()).hexdigest()}  {p}\n" for p in files)
pin = sha256(raw.encode()).hexdigest()
report = dict(architecture="timexer",start=start,update=end,snapshot_sha256=pin,
              validations=end//83129+int(end==1662500))
if case in report:
    report[case] = "bad"
print(json.dumps(report))
PY
printf dummy > pack
sha256sum source/train_timexer.py source/architectures/timexer.py > SHA256SUMS
sha256sum < pack | cut -d' ' -f1 > INPUT_SHA256
manifest=$(sha256sum < SHA256SUMS | cut -d' ' -f1)
archive=$(cat INPUT_SHA256)
printf -v zeros '%064d' 0
args=("$(command -v python3)" "$PWD/pack" "${zeros//0/a}" "${zeros//0/b}")
touch calls
overrides=()
run_case() {
    local expected=$1 rc=0
    shift
    env -i PATH=/usr/bin:/bin CUDA_VISIBLE_DEVICES=GPU-00000000-0000-0000-0000-000000000000 \
        SLURM_JOB_ID=73 SLURM_SUBMIT_DIR="$PWD" SLURM_TMPDIR="$tmp/scratch" \
        SLURM_JOB_ACCOUNT=gratis SLURM_JOB_QOS=job_gratis SLURM_JOB_PARTITION=gpu \
        SLURM_JOB_NUM_NODES=1 SLURM_NTASKS=1 SLURM_CPUS_PER_TASK=2 SLURM_MEM_PER_NODE=16384 \
        SLURM_GPUS_ON_NODE=1 SLURM_JOB_GPUS=3 CASE="${CASE:-ok}" "${overrides[@]}" \
        /bin/bash offline "${args[@]}" "$@" > log 2>&1 || rc=$?
    if grep -Fq PRIVATE_SENTINEL log || grep -Fq "$PWD" log; then exit 1; fi
    if [[ $expected == ok ]]; then
        [[ $rc == 0 ]]
        grep -qx "Completed arm=timexer start=$1 until=$2" log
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
pins=("$manifest" "$archive")
reject 0 1662501 "${pins[@]}"
reject 0 0 "${pins[@]}"
reject 0 100 "$zeros" "$archive"
reject 0 100 "$manifest" "$zeros"
reject 0 100 "${pins[@]}" "$zeros"
ln -s "$PWD" "$tmp/alias"
for bad in SLURM_JOB_ID=0 SLURM_ARRAY_JOB_ID=8 SLURM_ARRAY_TASK_ID=0 SLURM_RESTART_COUNT=1 \
           SLURM_JOB_ACCOUNT=other SLURM_JOB_QOS=other SLURM_JOB_PARTITION=other \
           SLURM_JOB_NUM_NODES=2 SLURM_NTASKS=2 SLURM_CPUS_PER_TASK=4 SLURM_MEM_PER_NODE=32768 \
           SLURM_GPUS_ON_NODE=2 SLURM_JOB_GPUS=2,3 SLURM_STEP_GPUS=0,1 CUDA_VISIBLE_DEVICES=0,1 \
           CUDA_VISIBLE_DEVICES= "SLURM_SUBMIT_DIR=$tmp" "SLURM_SUBMIT_DIR=$tmp/alias" \
           "SLURM_TMPDIR=$PWD"; do
    overrides=("$bad")
    reject 0 100 "${pins[@]}"
    grep -qx 'Stopped phase=preflight reconcile_lock=0' log
done
overrides=()
touch source/unlisted
reject 0 100 "${pins[@]}"
rm source/unlisted
mkdir arms/.timexer.lock
reject 0 100 "${pins[@]}"
rmdir arms/.timexer.lock
run_case ok 0 10 "${pins[@]}"
reject 0 10 "${pins[@]}"
prior=$(cd arms/timexer && sha256sum latest.pt progress.json | sha256sum | cut -d' ' -f1)
reject 10 20 "${pins[@]}"
reject 10 20 "${pins[@]}" "$zeros"
run_case ok 10 1662500 "${pins[@]}" "$prior"
[[ $(find attempts -name success | wc -l) == 2 ]]
[[ ! -e arms/.timexer.lock && -z $(ls -A "$tmp/scratch") ]]
mv arms/timexer finished
CASE=snapshot_sha256 run_case reject 0 10 "${pins[@]}"
[[ ! -e arms/.timexer.lock ]]
mv arms/timexer corrupt
CASE=fail run_case reject 0 10 "${pins[@]}"
[[ -d arms/.timexer.lock && $(find attempts -name success | wc -l) == 2 ]]
echo "Synthetic TimeXer wrapper checks passed"
