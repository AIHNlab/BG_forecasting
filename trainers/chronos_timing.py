"""Bounded timing only for an already loaded, trusted, frozen Chronos pipeline.

Call time_chronos(pipeline, view, expected_split=pin) after other workloads
have ended. Run exclusively in the process: RNG states are temporarily seeded
and restored, but CUDA peak counters are reset per history. Peaks include the
resident model and other live process allocations. Times include context
conversion, generation, median reduction and checks, excluding input staging
and model loading. No extra warm-up, scoring, checkpointing or model loading.
"""
from collections import defaultdict, deque
from contextlib import contextmanager
import math
import random
import re
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate

from trainers.chronos_reference import _check, _predict


def _require(condition):
    if not condition:
        raise ValueError("Invalid frozen Chronos timing input")


def _indices(view):
    # Pool visits per participant in the canonical order from validation_sample.
    groups = defaultdict(lambda: defaultdict(list))
    offset = 0
    for s in view.series:
        end = offset + len(s.origins)
        groups[s.cohort][s.record.person].extend(range(offset, end))
        offset = end
    _require(offset == len(view) > 0)
    rng = np.random.Generator(np.random.PCG64(42))
    strata = []
    for name in sorted(groups):
        people = []
        for person, indices in sorted(groups[name].items()):
            _require(0 < len(indices) <= 128)
            rng.shuffle(indices)
            people.append(indices)
        rng.shuffle(people)
        strata.append(deque(people))
    rng.shuffle(strata)
    queue = deque(strata)
    selected = []
    while queue and len(selected) < 32:
        people = queue.popleft()
        origins = people.popleft()
        selected.append(origins.pop())
        if origins:
            people.append(origins)
        if people:
            queue.append(people)
    return selected


@contextmanager
def _seeded(cuda):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu = torch.random.default_generator
    cpu_state = cpu.get_state()
    gpu_state = torch.cuda.get_rng_state(cuda) if cuda is not None else None
    try:
        random.seed(42)
        np.random.seed(42)
        cpu.manual_seed(42)
        if cuda is not None:
            with torch.cuda.device(cuda):
                torch.cuda.manual_seed(42)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        cpu.set_state(cpu_state)
        if cuda is not None:
            torch.cuda.set_rng_state(gpu_state, cuda)


def _measure(pipeline, batches, stats, history, cuda):
    with _seeded(cuda):
        if cuda is not None:
            torch.cuda.synchronize(cuda)
            torch.cuda.reset_peak_memory_stats(cuda)
        start = perf_counter()
        for batch in batches:
            point = _predict(pipeline, batch, stats, history)
            _require(point.shape == (len(batch["x"]), 24) and torch.isfinite(point).all())
            del point
        if cuda is not None:
            torch.cuda.synchronize(cuda)
        seconds = perf_counter() - start
        _require(math.isfinite(seconds) and seconds > 0)
        allocated = reserved = None
        if cuda is not None:
            allocated = torch.cuda.max_memory_allocated(cuda) / 2**20
            reserved = torch.cuda.max_memory_reserved(cuda) / 2**20
            _require(0 < allocated <= reserved)
    return dict(wall_seconds=seconds, peak_allocated_mib=allocated, peak_reserved_mib=reserved)


@torch.inference_mode()
def time_chronos(pipeline, view, *, expected_split):
    """Time 512 and 6 slots on identical origins, at most two batches of 16 each.

    Require a single-device torch module at pipeline.model with gradients
    disabled and all modules in evaluation mode. The device is inferred from
    parameters and buffers. Parameter-free CPU test doubles are supported.
    The fixed seed controls standard RNG streams, not nondeterministic kernels.
    """
    _check(view, sampled=True)
    _require(isinstance(expected_split, str) and re.fullmatch("[0-9a-f]{64}", expected_split)
             and view._chronos_split == expected_split and view.cfg.steps >= 512)
    model = getattr(pipeline, "model", None)
    _require(isinstance(model, torch.nn.Module) and callable(getattr(pipeline, "predict", None))
             and not any(m.training for m in model.modules())
             and not any(p.requires_grad for p in model.parameters()))
    devices = {t.device for t in (*model.parameters(), *model.buffers())}
    _require(len(devices) <= 1)
    device = next(iter(devices), None)
    _require(device is None or device.type in ("cpu", "cuda"))
    cuda = device if device is not None and device.type == "cuda" else None

    indices = _indices(view)
    batches = []
    for start in range(0, len(indices), 16):
        inputs = []
        for i in indices[start:start+16]:
            row = view[i]
            inputs.append(dict(x=row["x"], masked=row["masked"]))
        batches.append(default_collate(inputs))
    timings = {str(h): _measure(pipeline, batches, view.stats, h, cuda) for h in (512, 6)}
    return dict(origins=len(indices), batches_per_history=len(batches), samples=20,
                histories=timings)
