# Supplementary TimeXer first-cycle training

This entry is separate from the primary arms, pilot and evaluation family.
It fixes seed 42, all three masked historical channels and training-supported
metadata. Only standardized point error contributes to the objective. The
encoder and forecast projector use the matched Adam settings. The first cycle
has 19 validations at multiples of 83,129 followed by update 1,662,500.
The earliest strictly lowest validation score wins. Intermediate checkpoints
do not add validations. No second cycle is permitted by this launcher.

## Private package and inputs

Use a dedicated private package directory (0700), with the reviewed wrapper
at its root and a complete, immutable source tree under `source/`. Include
the matched training dependencies, `train_timexer.py`, `train_development.py`,
`architectures/timexer.py`, `trainers/resume_state.py`,
`trainers/frozen_checkpoint.py`, their dependencies, notices and licenses.
Keep the wrapper's approved hash separately. The source-only `SHA256SUMS`
must list every regular file relative to the root with the `source/` prefix.
`INPUT_SHA256` contains the approved development archive hash. No symlinks
in the source tree. Use an immutable development-only pack and environment.

The wrapper expects eight positional arguments in order. A continuation
requires a ninth.

1. Absolute Python executable with the pinned runtime and no user-site dependencies
2. Absolute development pack filename
3. Approved original split digest
4. Approved ordered train and validation input digest
5. Start update (0 for a new run)
6. Absolute inclusive endpoint, greater than start and at most 1,662,500
7. Independently retained SHA256 of the exact source manifest bytes
8. Independently retained SHA256 of the pack
9. Only when start is positive, the authenticated prior snapshot SHA256

Use lowercase 64-digit hex pins. The wrapper supplies explicit
`--architecture timexer`, a single H100 route and the exclusive output
`arms/timexer`. Defaults mirror the matched resource request. The time limit
does not imply that a full cycle fits in one segment. Use separate pilot
evidence for segment sizing. There is no array, automatic continuation or
automatic requeue.

Submit from the canonical package root. The wrapper and CLI require the
`gratis` account, `job_gratis` QoS, `gpu` partition, one node and task,
two CPUs per task, 16,384 MiB per node and one allocated GPU. Only one
device may be visible and the CLI checks that it is an H100. Both paths
reject restarts. Keep scratch outside the package and supply the canonical
pack path outside both scratch and `source/`.

## Local first cycle

Outside Slurm, run `python -B -m train_timexer` from the staged `source/`
directory with `--local-timexer --architecture timexer`. Use the same
`--pack`, `--digest`, `--input-digest`, `--package-sha256`, `--pack-sha256`,
`--start`, `--until`, `--output` and continuation-only `--resume-sha256` values
as for scheduled training. Set `CUDA_VISIBLE_DEVICES=0` for a single
RTX 2060 SUPER. The process rejects Slurm environment variables.
Create private `arms/` and `arms/.timexer.lock/` directories under the
package root. Use a separate owner-only `TMPDIR` created with
`mktemp -d /tmp/timexer.XXXXXXXXXX` and set `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
The two routes share the same development split, training schedule, output
reservation and snapshot checks. Keep a run on its original device and build.

## Checkpoint handoff

The wrapper writes private bounds and a result under a unique attempt. A
successful result contains `snapshot_sha256`. Retain it independently after
checking the job and step outcome, exact bounds, success marker and absence
of a live writer. It hashes the concatenated ASCII lines
`<lowercase file SHA256>  <basename>\n` (two spaces) for `latest.pt`,
`progress.json`, then `best.pt` if present. A best file is required once
validation has occurred. Never approve a new pin solely from an untrusted
resume directory.

An interrupted or uncertain step retains its reservation and scratch for
reconciliation. There is no signal-time save. Periodic saves are every
25,000 updates and at validations or segment endpoints. Resume only from
a separately authenticated, closed, consistent checkpoint or pause under
the exact training runtime. Inconsistent best and latest files, stale
progress, orphan temporary files or unknown state require reconciliation
or restoration of the last verified snapshot. The wrapper never removes
such evidence or overwrites a fresh-run collision. The status sidecar says
`mode=none` because reconstruction is off. It cannot identify the model
without the pinned package and checkpoint configuration.

Before resuming and after saving, the latest checkpoint and both copies
of any selected best must each match the training source's exact `commit`
and `dirty` fields. A staged package without Git records both as `None`.
A checkout records its commit and Boolean working-tree status. Keep the
reviewed source commit with the independent package manifest pin.

The directory lock and advisory file lock guard cooperating writers.
Source and input immutability and exclusive directory ownership are assumed.
Structural checks alone cannot distinguish substituted plausible moments
or RNG bytes. The external snapshot pin protects those bytes. CUDA RNG
encoding assumes the resume checker's 16-byte runtime contract.

## Offline synthetic checks

Run `python -B -m unittest discover -s tests -p test_train_timexer.py` and
`bash tests/test_timexer_cycle.sh`. The latter removes the step command
before executing a temporary copy with a generated local fixture.
