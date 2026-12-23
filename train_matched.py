"""One forecast-only arm on H100 or an explicit local LSTM device. Use the verified source/ package layout."""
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
    os.umask(0o077)
    summary_fd = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)


from train_development import checkpoint, require


def matched_history(path, plan, update, config, expected, *, final):
    history = checkpoint(path, plan, update, config, expected, final=final)
    # Only the omitted alarm head should have a null validation metric.
    for row in history:
        require(row["alarm_bce"] is None)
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


def run(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--architecture", choices=("matched", "lstm"), default="matched")
    parser.add_argument("--local-lstm", action="store_true",
                        help="Use the GPU named by BG_LOCAL_LSTM_GPU for LSTM only, outside Slurm")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    a = parser.parse_args(argv)
    require(0 <= a.start < a.until <= 1_662_500)
    require(all(re.fullmatch("[a-f0-9]{64}", v) for v in (a.digest, a.input_digest)))
    require(a.pack.is_absolute() and a.pack.is_file() and not a.pack.is_symlink()
            and a.output.is_absolute())
    require(not a.output.is_symlink() and (a.output.is_dir() if a.start else not a.output.exists()))

    import torch
    from data.windows import HORIZONS, STEP, nearest
    from pipeline.native_pack import read_pack
    from pipeline.native_data import datasets, DEVELOPMENT
    from trainers.native import fit, _package_identity, lstm_plan, lstm_windows
    from trainers.native_pilot import PLAN
    from trainers.native_run import input_digest
    from trainers.stage_c import check_blocks

    root = Path(__file__).resolve().parent.parent
    # Preserve standalone matched output paths, but reserve package arms by name.
    arms = root / "arms"
    if (a.architecture == "lstm" or a.output.is_relative_to(arms)
            or a.output.resolve().is_relative_to(arms)):
        require(not arms.is_symlink() and a.output == arms / a.architecture)
    manifest, pin = root / "SHA256SUMS", root / "INPUT_SHA256"
    # As in matched_pilot, the launcher verifies source files against SHA256SUMS.
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in (manifest, pin)))
    package = _package_identity()
    require(package and package == sha256(manifest.read_bytes()).hexdigest())
    archive = pin.read_text(encoding="ascii").strip()
    require(re.fullmatch("[a-f0-9]{64}", archive))
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1)
    gpu = torch.cuda.get_device_name(0)
    if a.local_lstm:
        require(a.architecture == "lstm" and not os.environ.get("SLURM_JOB_ID")
                and bool(gpu) and gpu == os.environ.get("BG_LOCAL_LSTM_GPU"))
    else:
        require(re.search(r"\bH100\b", gpu))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    require(torch.get_default_dtype() == torch.float32)
    plan = (lstm_plan(PLAN) if a.architecture == "lstm" else
            replace(PLAN, architecture="matched", mode="none"))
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
    if a.architecture == "lstm":
        train, val = lstm_windows(train), lstm_windows(val)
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

    config = dict(objective="point-only-v1", package_sha256=package,
                  device="cuda:0", gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                  plan=asdict(plan), split=a.digest, inputs=a.input_digest,
                  train_windows=len(train), validation_windows=len(val),
                  stats=train.stats.state(), settings=asdict(train.cfg))
    previous = []
    if a.start:
        previous = matched_history(a.output, plan, a.start, config, DEVELOPMENT, final=False)
    _, history = fit(train, val, plan, a.output, digest=a.digest, expected=DEVELOPMENT,
                     until_update=a.until, resume=bool(a.start), checkpoint_every=25_000,
                     device="cuda:0")
    saved = matched_history(a.output, plan, a.until, config, DEVELOPMENT, final=True)
    require(saved == history and saved[:len(previous)] == previous)
    return dict(architecture=plan.architecture, mode=plan.mode, start=a.start,
                update=a.until, validations=len(saved),
                train_windows=len(train), validation_windows=len(val))


if __name__ == "__main__":
    try:
        report = run(sys.argv[1:])
        os.write(summary_fd, (json.dumps(report, allow_nan=False) + "\n").encode())
    except BaseException:
        os.write(summary_fd, b"Forecast run failed. No result accepted.\n")
        sys.exit(1)
