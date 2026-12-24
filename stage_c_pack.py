"""One private packed development benchmark. Run from the frozen source root."""
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def checked_arm(raw, mode, summarize):
    if raw["mode"] != mode or raw["timed_batches"] != 100:
        raise ValueError
    arm = summarize(raw)
    required = {"fit_seconds", "peak_allocated_mib", "peak_reserved_mib",
                "peak_rss_mib", "first_write_s", "timed_batches", "block_seconds",
                "loader_seconds", "validation_windows_s"}
    if set(arm) != required or arm["timed_batches"] != 100:
        raise ValueError
    for key, value in arm.items():
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError
        if key != "loader_seconds" and value == 0:
            raise ValueError
    if arm["peak_reserved_mib"] < arm["peak_allocated_mib"]:
        raise ValueError
    return arm


def run(argv):
    pack, digest, output = argv
    pack, output = Path(pack), Path(output)
    if not pack.is_absolute() or not output.is_absolute() or not pack.exists():
        raise ValueError
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError
    if output.resolve().is_relative_to(pack.resolve(strict=True)):
        raise ValueError
    output.mkdir(mode=0o700, exist_ok=False)
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "4090" not in torch.cuda.get_device_name(0)):
        raise RuntimeError
    from pipeline.native_pack import read_pack
    from pipeline.native_data import datasets
    from trainers.stage_c import check_blocks, check_sample, arm_timings
    from trainers.development_timing import development_timing

    start = perf_counter()
    blocks = read_pack(pack, digest)
    check_blocks(blocks)
    data = datasets(blocks)
    timed = check_sample(data["validation"])
    train, valid = len(data["train"]), len(data["validation"])
    if train <= 0 or type(timed) is not int or not 0 < timed <= valid:
        raise ValueError
    prepared = perf_counter()
    with TemporaryDirectory(prefix="benchmark-", dir=os.environ["TMPDIR"]) as work:
        full, cgm = development_timing(data, digest, Path(work))
    end = perf_counter()
    if not (start < prepared < end):
        raise ValueError
    report = dict(split=digest, preparation_seconds=prepared-start,
                  timing_seconds=end-prepared, total_seconds=end-start,
                  train_windows=train, validation_windows=valid,
                  timed_validation_windows=timed,
                  full=checked_arm(full, "full", arm_timings),
                  cgm=checked_arm(cgm, "cgm", arm_timings))
    payload = json.dumps(report, allow_nan=False)
    partial = output / ".partial"
    try:
        with partial.open("x", encoding="utf-8") as stream:
            print(payload, file=stream)
        partial.rename(output / "timing.json")
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    # Silence native libraries and subprocesses as well as Python diagnostics.
    status = os.dup(2)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)
    try:
        run(sys.argv[1:])
    except BaseException:
        os.write(status, b"Stage C failed. No result accepted.\n")
        sys.exit(1)
