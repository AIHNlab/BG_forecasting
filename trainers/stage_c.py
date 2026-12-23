"""Bounded development timing. Run as python -m trainers.stage_c."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from data.windows import HORIZONS
from pipeline.native_data import DEVELOPMENT, datasets, prepare
from trainers.development_timing import development_timing, timing_validation


EXPECTED = frozenset({
    "Ohio", "Tidepool_SAP100", "Tidepool_HCL150", "T1DEXI", "AI4Food",
    "Shanghai_T2DM", "Glucobench_Colas", "Glucobench_Hall", "Glucobench_Weinstock",
})


def check_blocks(blocks):
    if DEVELOPMENT != EXPECTED or set(blocks) != {"train", "validation"}:
        raise ValueError("Unexpected development split")
    for role, group in blocks.items():
        if any(s.partition != role or s.cohort not in EXPECTED for s in group):
            raise ValueError("Unexpected recording partition or cohort")
        if {s.cohort for s in group if len(s.origins)} != EXPECTED:
            raise ValueError("Missing eligible development cohort")


def check_sample(validation):
    # Use the same deterministic sample as development_timing.
    sample = timing_validation(validation)
    columns = np.array(HORIZONS) - 1
    seen = {name: np.zeros(3, dtype=bool) for name in EXPECTED}
    for series in sample.series:
        present = seen[series.cohort]
        for origin in series.origins:
            if present.all():
                break
            values, _ = series.targets(origin)
            present |= np.isfinite(values[columns])
    if not all(row.all() for row in seen.values()):
        raise ValueError("Missing sampled validation horizon")
    return len(sample)


def arm_timings(arm):
    block = arm["training"]

    def mib(value):
        return None if value is None else float(value)

    return dict(fit_seconds=float(arm["fit_seconds"]),
                peak_allocated_mib=mib(arm["peak_allocated_mib"]),
                peak_reserved_mib=mib(arm["peak_reserved_mib"]),
                # Process high-water mark recorded at the timed training block.
                peak_rss_mib=mib(block["peak_rss_mib"]),
                first_write_s=float(arm["first_write_s"]),
                timed_batches=int(arm["timed_batches"]),
                block_seconds=float(block["seconds"]),
                loader_seconds=float(block["loader_seconds"]),
                validation_windows_s=float(arm["validation_windows_s"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True, help="Absolute source directory")
    parser.add_argument("--authorized-source-root", type=Path, required=True,
                        help="Repeat root only with prior authorization for source access, "
                             "including shared Glucobench tables and holdout inventory")
    parser.add_argument("--output", type=Path, required=True, help="New absolute directory outside root")
    parser.add_argument("--split-digest", required=True, help="Approved lowercase SHA-256")
    args = parser.parse_args(argv)
    if not args.root.is_absolute() or not args.output.is_absolute():
        parser.error("Absolute paths required")
    if args.authorized_source_root != args.root:
        parser.error("Authorization must cover the exact source root")
    if not re.fullmatch("[0-9a-f]{64}", args.split_digest):
        parser.error("Expected a lowercase SHA-256 digest")

    phase = "directory setup"
    try:
        root = args.root.resolve(strict=True)
        output = args.output
        if not root.is_dir() or output.resolve().is_relative_to(root):
            raise ValueError("Invalid source or output directory")
        output.mkdir(mode=0o700, exist_ok=False)
        # Helper diagnostics and loader exceptions may contain local paths.
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            phase = "preparation"
            start = perf_counter()
            blocks, digest = prepare(root, evaluation=False)
            phase = "split digest verification"
            if digest != args.split_digest:
                raise ValueError("Split mismatch")
            phase = "development cohort verification"
            check_blocks(blocks)
            phase = "window construction"
            data = datasets(blocks)
            phase = "sample horizon verification"
            timed = check_sample(data["validation"])
            prepared = perf_counter()
            phase = "development timing"
            with TemporaryDirectory(dir=output, prefix="private-") as tmp:
                arms = development_timing(data, digest, Path(tmp))
            done = perf_counter()
        phase = "aggregate reporting"
        full, cgm = arms
        if (full["mode"], cgm["mode"]) != ("full", "cgm"):
            raise ValueError("Unexpected benchmark arms")
        report = dict(split=digest, preparation_seconds=prepared - start,
                      timing_seconds=done - prepared, total_seconds=done - start,
                      train_windows=len(data["train"]), validation_windows=len(data["validation"]),
                      timed_validation_windows=timed,
                      full=arm_timings(full), cgm=arm_timings(cgm))
        payload = json.dumps(report, allow_nan=False)
        with (output / "timing.json").open("x") as stream:
            print(payload, file=stream)
        print(payload, flush=True)
    except Exception:
        print(f"Stage C failed during {phase}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
