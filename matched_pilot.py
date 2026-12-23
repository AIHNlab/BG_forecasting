"""Single-use matched development timing. Persist only an allowlist of timings."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def require(condition):
    if not condition:
        raise ValueError("Invalid pilot")


def benchmark(train, validation, sample, args, package, work):
    import torch
    from pipeline.native_data import DEVELOPMENT
    from trainers.native import build, evaluate, fit, lstm_plan
    from trainers.native_pilot import PLAN

    plan = (lstm_plan(PLAN) if args.architecture == "lstm" else
            replace(PLAN, architecture="matched", mode="none"))
    require(plan.batch_size == 32 and min(plan.batches_per_epoch, plan.cycle_updates) > 200)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    start = perf_counter()
    # Keep the full input identity in fit. No scheduled validation before step 200.
    _, history = fit(train, validation, plan, work, digest=args.digest, expected=DEVELOPMENT,
                     device="cuda:0", until_update=200, checkpoint_every=100, resume=False)
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - start
    checkpoint = work / "latest.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    config = state["config"]
    require(config["package_sha256"] == package and config["plan"] == asdict(plan)
            and config["settings"] == asdict(train.cfg) and config["objective"] == "point-only-v1"
            and config["inputs"] == args.input_digest and config["split"] == args.digest)
    require(state["update"] == 200 and state["draws"] == 200 * plan.batch_size
            and state["status"] == "paused" and state["history"] == history == []
            and state["best"] is None)
    warm, timed = state["performance"]
    require([warm["update"], timed["update"]] == [100, 200])
    for block in (warm, timed):
        require(math.isfinite(block["loss"]) and all(map(math.isfinite, block["components"].values())))
    require(all(torch.isfinite(t).all().item() for t in state["model"].values()))
    # restore() expects best.pt, which does not exist before scheduled validation.
    model = build(train, plan)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to("cuda:0").eval()
    torch.cuda.synchronize()
    start = perf_counter()
    report = evaluate(model, sample, plan.batch_size, expected=DEVELOPMENT)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    require(math.isfinite(report["score"]) and set(report["cohorts"]) == DEVELOPMENT)
    for row in report["cohorts"].values():
        require(len(row["windows"]) == 3 and min(row["windows"]) > 0)
    values = dict(fit_seconds=fit_seconds, warmup_seconds=warm["seconds"],
                  block_seconds=timed["seconds"], loader_seconds=timed["loader_seconds"],
                  first_write_s=warm["write_seconds"], validation_seconds=elapsed,
                  validation_windows_s=len(sample)/elapsed, checkpoint_bytes=checkpoint.stat().st_size,
                  peak_rss_mib=timed["peak_rss_mib"],
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    for key, value in values.items():
        require(type(value) in (float, int) and math.isfinite(value)
                and (value >= 0 if key == "loader_seconds" else value > 0))
    require(values["peak_reserved_mib"] >= values["peak_allocated_mib"])
    return dict(warmup_batches=100, timed_batches=100, validation_windows=len(sample), **values)


def run(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--architecture", choices=("matched", "lstm"), default="matched")
    parser.add_argument("--local-lstm", action="store_true",
                        help="Use the GPU named by BG_LOCAL_LSTM_GPU for LSTM only, outside Slurm")
    parser.add_argument("--expected-sample-size", type=int, required=True,
                        help="Number of timing windows from an independent preflight")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args(argv)
    require(a.expected_sample_size > 0)
    root = Path(__file__).resolve().parent.parent
    archive = (root / "INPUT_SHA256").read_text(encoding="ascii").strip()
    package = sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
    require(all(re.fullmatch("[a-f0-9]{64}", x) for x in (a.digest, a.input_digest, archive)))
    require(a.pack.is_absolute() and a.pack.is_file() and not a.pack.is_symlink())
    result_dir = "result-lstm" if a.architecture == "lstm" else "result"
    require(a.output.is_absolute() and a.output == root / result_dir)
    a.output.mkdir(mode=0o700, exist_ok=False)

    import torch
    from pipeline.native_data import datasets
    from pipeline.native_pack import read_pack
    from trainers.development_timing import timing_validation
    from trainers.native import lstm_windows
    from trainers.native_run import input_digest
    from trainers.stage_c import check_blocks, check_sample

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1)
    gpu = torch.cuda.get_device_name(0)
    if a.local_lstm:
        require(a.architecture == "lstm" and not os.environ.get("SLURM_JOB_ID")
                and bool(gpu) and gpu == os.environ.get("BG_LOCAL_LSTM_GPU"))
    else:
        require(re.search(r"\bH100\b", gpu))
    start = perf_counter()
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
    sample = timing_validation(val, per_visit=16, seed=42)
    require(check_sample(val) == len(sample) == a.expected_sample_size)
    prepared = perf_counter() - start
    with TemporaryDirectory(dir=os.environ["TMPDIR"], prefix="pilot-") as tmp:
        result = benchmark(train, val, sample, a, package, Path(tmp) / "fit")
    require(math.isfinite(prepared) and prepared > 0)
    payload = json.dumps(dict(preparation_seconds=prepared, **result), allow_nan=False)
    partial = a.output / ".partial"
    try:
        with partial.open("x", encoding="utf-8") as stream:
            print(payload, file=stream)
        partial.rename(a.output / "timing.json")
    finally:
        partial.unlink(missing_ok=True)
    return a.architecture


if __name__ == "__main__":
    os.umask(0o077)
    status = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)
    try:
        arm = run(sys.argv[1:])
    except BaseException:
        os.write(status, b"Forecast pilot failed. No result accepted.\n")
        sys.exit(1)
    os.write(status, b"LSTM pilot complete.\n" if arm == "lstm" else b"Matched pilot complete.\n")
