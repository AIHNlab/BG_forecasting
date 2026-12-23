"""One native first-cycle arm. Launch with -B from a trusted, immutable source package."""
import argparse
from hashlib import sha256
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.umask(0o077)
    summary_fd = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)


from train_development import checkpoint, require


def control_history(path, plan, update, config, expected, *, final):
    history = checkpoint(path, plan, update, config, expected, final=final)
    for row in history:
        alarms = row["alarm_bce"]
        if plan.optimize_alarms:
            require(isinstance(alarms, list) and len(alarms) == 2
                    and all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in alarms))
        else:
            require(alarms is None)
        require(type(row["score"]) in (float, int) and row["score"] >= 0)
        vectors = [row["rmse"]]
        for cohort in row["cohorts"].values():
            vectors.extend((cohort["rmse"], cohort["mae"]))
            for counts in (cohort["people"], cohort["windows"]):
                require(len(counts) == 3 and all(type(n) is int and n > 0 for n in counts))
        for values in vectors:
            require(len(values) == 3 and all(type(x) in (float, int) and math.isfinite(x)
                                             and x >= 0 for x in values))
    return history


def control_plan(mode, alarms, seed, ablation="none"):
    from trainers.native_pilot import PLAN
    return replace(PLAN, mode=mode, optimize_alarms=alarms == "on", seed=seed, ablation=ablation)


def verify_source(root, manifest):
    # Same source-only sha256sum format as matched-cycle. Reject unlisted files too.
    source = root / "source"
    require(source.is_dir() and not source.is_symlink() and (source / "train_control.py").is_file())
    files = []
    def fail(error):
        raise error

    for directory, dirs, names in os.walk(source, onerror=fail):
        require(all(not (Path(directory) / name).is_symlink() for name in dirs))
        for name in names:
            path = Path(directory) / name
            require(path.is_file() and not path.is_symlink())
            files.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
    payload = manifest.read_bytes()
    require(sorted(payload.decode().splitlines()) == sorted(files))
    return sha256(payload).hexdigest()


def run(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--ablation", default="none", choices=(
        "none", "no_diagnosis_treatment", "no_metadata", "no_missing_token",
        "no_channel_embedding", "context_1d"))
    parser.add_argument("--mode", choices=("full", "cgm", "none"), required=True)
    parser.add_argument("--alarms", choices=("on", "off"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    # argparse otherwise silently accepts repeated options and uses the last value.
    flags = [arg.partition("=")[0] for arg in argv if arg.startswith("--")]
    if len(set(flags)) != len(flags):
        parser.error("Repeated option")
    a = parser.parse_args(argv)
    require(0 <= a.start < a.until <= 1_662_500)
    require(all(re.fullmatch("[a-f0-9]{64}", v) for v in (a.digest, a.input_digest)))
    require(a.pack.is_absolute() and a.pack.is_file() and not a.pack.is_symlink()
            and a.output.is_absolute())
    require(not a.output.is_symlink() and (a.output.is_dir() if a.start else not a.output.exists()))

    source = Path(__file__).absolute().parent
    root = source.parent
    arms = root / "arms"
    require(source == root / "source" and source.resolve() == source)
    arm = f"{a.mode}-{a.alarms}-s{a.seed}"
    if a.ablation != "none":
        arm += f"-{a.ablation}"
    require(arm not in {"full-on-s42", "cgm-on-s42"})
    require(not arms.is_symlink() and a.output == arms / arm)
    manifest, pin = root / "SHA256SUMS", root / "INPUT_SHA256"
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in (manifest, pin)))
    package = verify_source(root, manifest)
    archive = pin.read_text(encoding="ascii").strip()
    require(re.fullmatch("[a-f0-9]{64}", archive))

    import torch
    import numpy as np
    from data.windows import Settings, HORIZONS, STEP, nearest
    from pipeline.native_pack import read_pack
    from pipeline.native_data import datasets, DEVELOPMENT
    from trainers.native import fit, _package_identity
    from trainers.native_run import input_digest
    from trainers.stage_c import check_blocks

    require(package == _package_identity())
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1)
    gpu = torch.cuda.get_device_name(0)
    require(gpu == "NVIDIA GeForce RTX 4090" or re.search(r"\bH100\b", gpu))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    require(torch.get_default_dtype() == torch.float32)
    plan = control_plan(a.mode, a.alarms, a.seed, a.ablation)
    require(plan.cycle_updates == 1_662_500)
    with a.pack.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        require(h.hexdigest() == archive)
        stream.seek(0)
        blocks = read_pack(stream, a.digest)
    check_blocks(blocks)
    data = datasets(blocks)
    train, val = data["train"], data["validation"]
    require(train.cfg == val.cfg == Settings() and train.augment and not val.augment)
    require(input_digest(train, val) == a.input_digest)
    for role in ("train", "validation"):
        require(len(data[role]) == sum(len(s.origins) for s in blocks[role]) > 0)

    # Full validation coverage, using the frozen 120 s tolerance (< half a step).
    missing = {(c, h) for c in DEVELOPMENT for h in HORIZONS}
    for s in val.series:
        for h in HORIZONS:
            key = (s.cohort, h)
            if key in missing and (nearest(s.times, s.origins + h * STEP,
                                           s.cfg.target_seconds * 1e9) >= 0).any():
                missing.remove(key)
    require(not missing)

    config = dict(objective=plan.objective, package_sha256=package,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                  device="cuda:0", gpu=gpu, cuda=torch.version.cuda,
                  plan=asdict(plan), split=a.digest, inputs=a.input_digest,
                  train_windows=len(train), validation_windows=len(val),
                  stats=train.stats.state(), settings=asdict(train.cfg))
    previous = []
    if a.start:
        previous = control_history(a.output, plan, a.start, config, DEVELOPMENT, final=False)
    _, history = fit(train, val, plan, a.output, digest=a.digest, expected=DEVELOPMENT,
                     until_update=a.until, resume=bool(a.start), checkpoint_every=25_000,
                     device="cuda:0")
    saved = control_history(a.output, plan, a.until, config, DEVELOPMENT, final=True)
    require(saved == history and saved[:len(previous)] == previous)
    return dict(architecture=plan.architecture, mode=plan.mode, alarms=a.alarms, seed=plan.seed,
                ablation=plan.ablation, start=a.start,
                update=a.until, validations=len(saved),
                train_windows=len(train), validation_windows=len(val))


if __name__ == "__main__":
    try:
        report = run(sys.argv[1:])
        os.write(summary_fd, (json.dumps(report, allow_nan=False) + "\n").encode())
    except BaseException:
        os.write(summary_fd, b"Control run failed. No result accepted.\n")
        sys.exit(1)
