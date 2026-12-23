"""Isolated synthetic-only timing for native controls. No CLI or real inputs.

Use a dedicated process and private local TMPDIR. Example:
    benchmark_prefetch(plan=PLAN, device="cpu")
The caller supplies a frozen native Plan and the intended runtime settings.
No model selection, validation, persistent artifacts or changes to fit defaults.
Two short warm-ups and four fresh ABBA runs each checkpoint only at the end.
Use fit_wall_s for end-to-end costs including initialization, final save and
producer shutdown. block_s excludes these costs. loader_wait_s measures exposed
main-thread waiting only. Do not add it to block_s. Isolate devices externally;
an explicitly requested CUDA run resets the trainer's peak memory counters.
"""
from contextlib import redirect_stderr, redirect_stdout
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from data.windows import Settings
from trainers.native import Plan, fit
from trainers.native_pilot import PLAN, read_state, synthetic
from trainers.native_run import random_state, restore_random


def _require(ok):
    if not ok:
        raise RuntimeError("Synthetic prefetch timing or replay check failed")


def _same(a, b):
    # Avoid rendering model or RNG contents in comparison failures.
    _require(type(a) is type(b))
    if torch.is_tensor(a):
        _require(a.dtype == b.dtype and torch.equal(a, b))
    elif isinstance(a, dict):
        _require(a.keys() == b.keys())
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        _require(len(a) == len(b))
        for x, y in zip(a, b):
            _same(x, y)
    else:
        _require(a == b)


def _trial(data, plan, device, updates, ahead):
    with TemporaryDirectory(prefix="native-synthetic-") as tmp:
        path = Path(tmp) / "trial"
        if device == "cuda:0":
            torch.cuda.synchronize(0)
        start = perf_counter()
        best, history = fit(*data, plan, path, digest="synthetic-prefetch-v1",
                            expected={"Ohio"}, device=device, until_update=updates,
                            checkpoint_every=updates, prefetch_training=ahead)
        if device == "cuda:0":
            torch.cuda.synchronize(0)
        elapsed = perf_counter() - start
        state = read_state(path)
    _require(best is None and state["best"] is None and history == state["history"] == []
             and state["status"] == "paused" and state["update"] == updates
             and state["draws"] == updates * plan.batch_size)
    block, = state.pop("performance")
    _require(block["update"] == updates and math.isfinite(block["loss"])
             and all(math.isfinite(v) for v in block["components"].values())
             and all(torch.isfinite(t).all().item() for t in state["model"].values()))
    times = dict(fit_wall_s=elapsed, block_s=block["seconds"], loader_wait_s=block["loader_seconds"])
    _require(all(math.isfinite(x) for x in times.values()) and elapsed > 0
             and 0 < times["block_s"] <= elapsed and 0 <= times["loader_wait_s"] <= times["block_s"])
    return state, times


def benchmark_prefetch(*, plan=PLAN, settings=Settings(), updates=50, device="cpu"):
    """Return timings only after exact replay checks. CPU unless explicitly selected."""
    if (not isinstance(plan, Plan) or plan.architecture != "native"
            or not isinstance(settings, Settings) or settings.stride != 1
            or type(updates) is not int or not 2 <= updates <= 100
            or updates >= min(plan.batches_per_epoch, plan.cycle_updates, plan.max_updates)
            or device not in ("cpu", "cuda:0")):
        raise ValueError("Expected a bounded native pilot before any validation")
    if device == "cuda:0" and (torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0):
        raise ValueError("Require exactly one assigned CUDA device")
    initial = random_state(device)
    timings = {"serial": [], "prefetch": []}
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            data = synthetic(settings, count=4096)
            for warmup, order in ((True, (False, True)), (False, (False, True, True, False))):
                length = 2 if warmup else updates
                reference = None
                for ahead in order:
                    state, times = _trial(data, plan, device, length, ahead)
                    if reference is None:
                        reference = state
                    else:
                        _same(reference, state)
                    del state
                    if not warmup:
                        timings["prefetch" if ahead else "serial"].append(times)
                del reference
    finally:
        restore_random(initial)
    summary = {label: {key: median(t[key] for t in runs) for key in runs[0]}
               for label, runs in timings.items()}
    return dict(updates_per_trial=updates, batch_size=plan.batch_size,
                trials=timings, medians=summary,
                wall_speedup=summary["serial"]["fit_wall_s"]/summary["prefetch"]["fit_wall_s"])
