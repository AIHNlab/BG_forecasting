"""Explicit, pinned first-cycle TimeXer segments. Use the dedicated wrapper."""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.umask(0o077)
    summary_fd = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)

from train_development import checkpoint, require


def _update(text):
    require(re.fullmatch(r"0|[1-9][0-9]{0,6}", text))
    return int(text)


def _args(argv):
    from trainers.stage_c import LauncherParser

    parser = LauncherParser()
    parser.add_argument("--architecture", choices=("timexer",), required=True)
    parser.add_argument("--local-timexer", action="store_true",
                        help="Explicit single-device run outside Slurm on an RTX 2060 SUPER")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--package-sha256", required=True)
    parser.add_argument("--pack-sha256", required=True)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=_update, required=True)
    parser.add_argument("--until", type=_update, required=True)
    a = parser.parse_args(argv)
    require(0 <= a.start < a.until <= 1_662_500)
    require((a.resume_sha256 is not None) == bool(a.start))
    pins = [a.digest, a.input_digest, a.package_sha256, a.pack_sha256]
    if a.start:
        pins.append(a.resume_sha256)
    require(all(re.fullmatch("[0-9a-f]{64}", v) for v in pins))
    require(a.pack.is_absolute() and a.pack.is_file() and not a.pack.is_symlink()
            and a.output.is_absolute())
    return a


def _private(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o700)


@contextmanager
def _reservation(root, a):
    arms = root / "arms"
    lock = arms / ".timexer.lock"
    for p in (root, arms, lock):
        _private(p)
    require(a.output == arms / "timexer" and not a.output.is_symlink())
    fd = os.open(lock, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.start:
            _private(a.output)
            require(_snapshot(a.output) == a.resume_sha256)
        else:
            require(not a.output.exists())
        yield
    finally:
        os.close(fd)


def _hash(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _snapshot(path):
    """Bind the exact private files before any torch.load, including optional best."""
    _private(path)
    names = ["latest.pt", "progress.json"]
    if (path / "best.pt").exists():
        names.append("best.pt")
    require({p.name for p in path.iterdir()} == set(names))
    h = sha256()
    for name in names:
        p = path / name
        info = p.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and info.st_nlink == 1 and info.st_size > 0)
        with p.open("rb") as stream:
            h.update(f"{_hash(stream)}  {name}\n".encode("ascii"))
    return h.hexdigest()


def _development(a):
    from data.windows import Settings, HORIZONS, STEP, nearest
    from pipeline.native_data import datasets, DEVELOPMENT
    from pipeline.native_pack import read_pack
    from trainers.native_run import input_digest
    from trainers.stage_c import check_blocks

    with a.pack.open("rb") as stream:
        require(_hash(stream) == a.pack_sha256)
        stream.seek(0)
        blocks = read_pack(stream, a.digest)
    check_blocks(blocks)
    data = datasets(blocks)
    train, val = data["train"], data["validation"]
    require(train.cfg == val.cfg == Settings() and train.augment and not val.augment)
    require(input_digest(train, val) == a.input_digest)
    for role in ("train", "validation"):
        require(len(data[role]) == sum(len(s.origins) for s in blocks[role]) > 0)
    missing = {(c, h) for c in DEVELOPMENT for h in HORIZONS}
    for s in val.series:
        for h in HORIZONS:
            key = (s.cohort, h)
            if key in missing and (nearest(s.times, s.origins + h * STEP,
                                           s.cfg.target_seconds * 1e9) >= 0).any():
                missing.remove(key)
    require(not missing)
    return train, val


def _verify(path, train, plan, config, expected, update, *, device, prior=None):
    """Check a stable pair and sidecar under the exclusive arm reservation."""
    import torch
    from trainers.native import _version
    from trainers.resume_state import check_resume_state, _same, _tensor

    before = _snapshot(path)
    require(prior is None or before == prior)
    history = checkpoint(path, plan, update, config, expected, final=prior is None)
    state = torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
    # Use the training source, never a checkpoint, as the version authority.
    # In a staged source tree without Git both fields are explicitly None.
    version = _version()
    require(_same(state.get("version"), version))
    require(state["config"] == config and state["history"] == history and len(history) <= 20)
    require(all(set(row["components"]) == {"forecast"}
                and row["components"]["forecast"] == row["loss"] >= 0 for row in state["performance"]))
    check_resume_state(state, train, plan=plan, update=update, expected=expected, device=device)
    best = state["best"]
    if best is not None:
        # The shared metadata comparison alone treats False and 0 as equal.
        saved = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        require(_same(best.get("version"), version) and _same(saved.get("version"), version))
        require(best["epoch"] == (best["update"] - 1) // plan.batches_per_epoch
                and best["model"].keys() == state["model"].keys()
                and all(_tensor(best["model"][k], t) for k, t in state["model"].items()))
    progress = json.loads((path / "progress.json").read_bytes())
    require(progress == dict(mode="none", update=update, status=state["status"],
                             package_sha256=config["package_sha256"], validations=len(history),
                             best_update=state["selection"]["best_update"],
                             validation=history[-1] if history else None))
    require(before == _snapshot(path))
    return history, before


def _segment(a, train, val, plan, expected, *, device):
    import numpy as np
    import torch
    from trainers.native import fit

    require(plan.architecture == "timexer" and plan.seed == 42 and a.until <= plan.cycle_updates)
    config = dict(objective=plan.objective, plan=asdict(plan), settings=asdict(train.cfg),
                  package_sha256=a.package_sha256, split=a.digest, inputs=a.input_digest,
                  train_windows=len(train), validation_windows=len(val), stats=train.stats.state(),
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__))
    if device == "cuda:0":
        config.update(device=device, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    previous = []
    if a.start:
        previous, _ = _verify(a.output, train, plan, config, expected, a.start,
                              device=device, prior=a.resume_sha256)
    _, history = fit(train, val, plan, a.output, digest=a.digest, expected=expected,
                     until_update=a.until, resume=bool(a.start), checkpoint_every=25_000,
                     device=device)
    saved, pin = _verify(a.output, train, plan, config, expected, a.until, device=device)
    require(saved == history and saved[:len(previous)] == previous)
    return dict(architecture="timexer", start=a.start, update=a.until,
                validations=len(saved), snapshot_sha256=pin)


def _launch(a):
    from trainers.stage_c import matched_launch

    entry = Path(__file__).absolute()
    source = entry.parent
    require(source.name == "source" and entry.resolve() == entry and Path.cwd() == source)
    require((source / "architectures/timexer.py").is_file())
    scratch = Path(os.environ.get("TMPDIR", ""))
    require(scratch.is_absolute() and scratch.resolve() == scratch
            and re.fullmatch(r"timexer\.[A-Za-z0-9]{10}", scratch.name)
            and not scratch.is_relative_to(source.parent) and not source.parent.is_relative_to(scratch))
    _private(scratch)
    require(a.pack.resolve() == a.pack and not a.pack.is_relative_to(scratch)
            and not a.pack.is_relative_to(source))
    if a.local_timexer:
        require(not any(k.startswith(("SLURM_", "SLURMD_", "SBATCH_", "SRUN_", "SALLOC_"))
                        for k in os.environ))
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0")
        from trainers.stage_c import verify_source
        from trainers.native import _package_identity
        import torch

        root = source.parent
        archive = root / "INPUT_SHA256"
        require(archive.is_file() and not archive.is_symlink()
                and archive.read_text(encoding="ascii").strip() == a.pack_sha256)
        require(verify_source(root, root / "SHA256SUMS", entry.name)
                == a.package_sha256 == _package_identity())
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1
                and torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 2060 SUPER")
        return root

    require(str(source.parent) == os.environ.get("SLURM_SUBMIT_DIR")
            and scratch.parent == Path(os.environ.get("SLURM_TMPDIR") or "/tmp"))
    # Check the effective allocation, including GPUs hidden by a visibility mask.
    allocation = dict(SLURM_JOB_ACCOUNT="gratis", SLURM_JOB_QOS="job_gratis",
                      SLURM_JOB_PARTITION="gpu", SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1",
                      SLURM_CPUS_PER_TASK="2", SLURM_MEM_PER_NODE="16384", SLURM_GPUS_ON_NODE="1")
    require(all(os.environ.get(k) == v for k, v in allocation.items()))
    require(all(not os.environ.get(k) for k in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"))
            and os.environ.get("SLURM_RESTART_COUNT", "0") == "0")
    for key in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
        if key == "CUDA_VISIBLE_DEVICES" or key in os.environ:
            require(re.fullmatch(r"[0-9]+|GPU-[0-9A-Fa-f-]+", os.environ.get(key, "")))
    # The shared route verifies the job ID, actual single visible H100 and source manifest.
    a.local_lstm = False
    root, package, archive, _ = matched_launch(__file__, a)
    require(root == source.parent and package == a.package_sha256 and archive == a.pack_sha256)
    return root


def run(argv):
    a = _args(argv)
    root = _launch(a)
    with _reservation(root, a):
        import torch
        from pipeline.native_data import DEVELOPMENT
        from trainers.native import timexer_plan
        from trainers.native_pilot import PLAN

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        require(torch.get_default_dtype() == torch.float32)
        plan = timexer_plan(PLAN)
        require(plan.cycle_updates == 1_662_500 and plan.batches_per_epoch == 83_129)
        train, val = _development(a)
        return _segment(a, train, val, plan, DEVELOPMENT, device="cuda:0")


if __name__ == "__main__":
    try:
        report = run(sys.argv[1:])
        os.write(summary_fd, (json.dumps(report, allow_nan=False) + "\n").encode())
    except BaseException:
        os.write(summary_fd, b"TimeXer segment failed. No result accepted.\n")
        sys.exit(1)
