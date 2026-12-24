"""Private secondary comparison, one authenticated outer partition at a time.

The caller verifies manifest, split, scaler, settings and frozen model identity,
pins input_digest(rows.data) independently, and keeps rows and outputs immutable.
Pin full_prediction_digest at the original ordered inference boundary. It cannot
establish provenance of a misordered array presented for the first time.
Never pass the sample to full-population metrics or validation calibration.
Only alignment_report returns shareable counts. No scoring, loading or fitting.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re

import numpy as np
import torch
from torch.utils.data import default_collate

from trainers.chronos_reference import _eligible, _predict
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows


def _require(ok):
    if not ok:
        raise ValueError("Invalid outer Chronos inputs or forecast alignment")


@dataclass(frozen=True, repr=False)
class _Sample:
    partition: str
    inputs: str
    settings_pin: str
    indices: tuple
    people: int
    eligible_people: int
    population: int

    @property
    def binding(self):
        # Recompute from the actual selection even when consuming saved batches.
        header = [self.partition, self.inputs, self.settings_pin, self.people,
                  self.eligible_people, self.population]
        h = sha256(b"outer-chronos-v1\0")
        h.update(json.dumps(header, separators=(",", ":")).encode())
        h.update(np.asarray(self.indices, dtype=">i8").tobytes())
        return h.hexdigest()


@dataclass(frozen=True, repr=False)
class _Batch:
    binding: str
    history: int
    indices: tuple
    predictions: torch.Tensor


def outer_sample(rows, *, expected_inputs):
    """Pool visits per cohort/person and apply validation_sample's exact RNG rule."""
    _require(type(rows) is _OuterRows and type(expected_inputs) is str
             and re.fullmatch("[0-9a-f]{64}", expected_inputs))
    rows._check()
    _require(rows.settings.stride == 1 and rows.settings.steps >= 512
             and input_digest(rows.data) == expected_inputs)
    groups = defaultdict(dict)
    offset = 0
    for s in rows.data.series:
        groups[s.cohort, s.record.person][s.record.dataset, s.record.visit] = (s, offset)
        offset += len(s.origins)
    selected, covered = [], set()
    people = 0
    for person, visits in sorted(groups.items()):
        candidates = []
        for _, (s, base) in sorted(visits.items()):
            candidates.append(base + s.origins.searchsorted(_eligible(s)))
        pool = np.concatenate(candidates)
        if not len(pool):
            continue
        covered.add(person[0])
        people += 1
        # Keep this domain string identical to the validation reference.
        key = json.dumps(["chronos-validation-v1", 42, *person], separators=(",", ":")).encode()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(sha256(key).digest(), "big")))
        local = np.sort(rng.choice(len(pool), min(128, len(pool)), replace=False))
        selected.extend(pool[local].tolist())
    _require(covered == rows.cohorts and offset == len(rows))
    settings = [asdict(rows.settings), rows.data.stats.state()]
    pin = sha256(json.dumps(settings, sort_keys=True, allow_nan=False,
                            separators=(",", ":")).encode()).hexdigest()
    return _Sample(rows.partition, expected_inputs, pin, tuple(selected),
                   len(groups), people, len(rows))


def prediction_batches(pipeline, rows, sample, *, expected_inputs, history=512, batch_size=32):
    """Stream private CPU point forecasts in canonical sample order.

    Lock the pipeline version, generation RNG and batch size upstream. The
    sampling seed controls origin selection only, as in chronos_reference.
    """
    _require(type(sample) is _Sample and type(history) is int and history in (512, 6)
             and type(batch_size) is int and batch_size > 0)
    _require(sample == outer_sample(rows, expected_inputs=expected_inputs))
    model = getattr(pipeline, "model", None)
    _require(isinstance(model, torch.nn.Module) and callable(getattr(pipeline, "predict", None))
             and not any(m.training for m in model.modules())
             and not any(p.requires_grad for p in model.parameters()))
    binding = sample.binding
    for start in range(0, len(sample.indices), batch_size):
        indices = sample.indices[start:start + batch_size]
        inputs = []
        for index in indices:
            row = rows[index]
            inputs.append(dict(x=row["x"], masked=row["masked"]))
        values = _predict(pipeline, default_collate(inputs), rows.data.stats, history)
        yield _Batch(binding, history, indices, values)


def full_prediction_digest(predictions, *, expected_inputs):
    """Bind ordered full-population mg/dL forecasts to their verified input pin."""
    _require(type(expected_inputs) is str and re.fullmatch("[0-9a-f]{64}", expected_inputs)
             and type(predictions) is np.ndarray and predictions.ndim == 2
             and predictions.shape[1] == 24 and predictions.dtype.kind == "f"
             and predictions.itemsize in (4, 8))
    dtype = predictions.dtype.newbyteorder("<")
    h = sha256(b"outer-chronos-full-v1\0" + expected_inputs.encode() + dtype.str.encode())
    for start in range(0, len(predictions), 8192):
        block = np.ascontiguousarray(predictions[start:start+8192], dtype=dtype)
        _require(np.isfinite(block).all())
        h.update(block.view(np.uint8))
    return h.hexdigest()


def _checked(sample, batches, history):
    _require(type(sample) is _Sample and type(history) is int and history in (512, 6))
    binding = sample.binding
    cursor = 0
    for batch in batches:
        _require(type(batch) is _Batch and batch.binding == binding
                 and batch.history == history and type(batch.indices) is tuple and batch.indices
                 and all(type(i) is int for i in batch.indices))
        n = len(batch.indices)
        point = batch.predictions
        _require(batch.indices == sample.indices[cursor:cursor+n]
                 and isinstance(point, torch.Tensor) and point.device.type == "cpu"
                 and point.shape == (n, 24) and point.is_floating_point()
                 and torch.isfinite(point).all())
        cursor += n
        yield batch
    _require(cursor == len(sample.indices))


def paired_batches(sample, batches, predictions, *, expected_prediction_digest, history):
    """Yield private (full indices, Chronos, comparator) in mg/dL. Exhaust before acceptance."""
    _require(type(sample) is _Sample and type(predictions) is np.ndarray
             and predictions.ndim == 2 and len(predictions) == sample.population and not predictions.flags.writeable
             and type(expected_prediction_digest) is str
             and full_prediction_digest(predictions, expected_inputs=sample.inputs)
             == expected_prediction_digest)
    for batch in _checked(sample, batches, history):
        yield batch.indices, batch.predictions, predictions[list(batch.indices)]


def alignment_report(sample, batches, *, history):
    """Exhaust one stream with exact index, partition binding and coverage checks."""
    count = sum(1 for _ in _checked(sample, batches, history))
    return dict(partition=sample.partition, history=history, batches=count,
                origins=len(sample.indices), population=sample.population,
                participants=sample.people, sampled_participants=sample.eligible_people)
