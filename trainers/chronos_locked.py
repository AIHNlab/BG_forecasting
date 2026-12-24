"""Private offline Chronos inference, one complete 512- or 6-slot run per call.

Independently approve the sample before inference. Verify model/checkpoint,
software, backend, source inventory and split upstream. Keep inputs immutable
and exhaust each iterator before accepting results. Run exclusively in one
process. Python, NumPy legacy and torch default generators are isolated across
yields, not concurrent threads or private pipeline generators. Alternative
order or batch shapes can change Monte Carlo draws even at the same seed.
"""
from dataclasses import asdict
from hashlib import sha256
import json
import re

import numpy as np
import torch
from torch.utils.data import default_collate

from trainers.chronos_reference import _check, _predict
from trainers.chronos_timing import _seeded
from trainers.native_run import input_digest, random_state, restore_random
from trainers.origin_stats import ValidationRows
from trainers.outer_chronos import _Batch, _Sample, outer_sample
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _execution


def _require(ok):
    if not ok:
        raise ValueError("Invalid locked Chronos run")


def validation_sample_pin(view, *, expected_split):
    """Compute before model access on validation_sample's approved output."""
    _check(view, sampled=True)
    _require(type(expected_split) is str and re.fullmatch("[0-9a-f]{64}", expected_split)
             and view._chronos_split == expected_split and view.cfg.steps >= 512)
    prior = None
    for s in view.series:
        key = (s.cohort, s.record.person, s.record.dataset, s.record.visit)
        _require((prior is None or prior < key) and not s.origins.flags.writeable
                 and len(s.origins) and (np.diff(s.origins) > 0).all())
        prior = key
    _require(np.array_equal(view.ends, np.cumsum([len(s.origins) for s in view.series])))
    payload = [input_digest(view), asdict(view.cfg), view.stats.state()]
    return sha256(b"chronos-validation-locked-v1\0" + json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _model(pipeline, model, device):
    _require(isinstance(model, torch.nn.Module) and pipeline.model is model
             and callable(getattr(pipeline, "predict", None))
             and not any(m.training for m in model.modules()))
    tensors = (*model.parameters(), *model.buffers())
    _require(any(t.dtype == torch.float32 for t in tensors)
             and all(t.device == torch.device(device) and not t.requires_grad
                     and not t.is_complex() and (not t.is_floating_point() or t.dtype == torch.float32)
                     for t in tensors))


def _run(pipeline, rows, indices, history, device, binding=None):
    _require(type(history) is int and history in (512, 6)
             and type(device) is str and device in ("cpu", "cuda:0") and len(indices))
    _require(device != "cpu" or torch.get_float32_matmul_precision() == "highest")
    model = getattr(pipeline, "model", None)
    data = rows.data
    # Snapshot ordered visit identities and sampled times before the first yield.
    # Do not trust mutable Windows.ends or a caller's reordered list on resume.
    ends = data.ends.copy()
    keys = tuple(s.record.key for s in data.series)
    stamps = np.empty(len(indices), dtype=np.int64)
    for pos, i in enumerate(indices):
        k = ends.searchsorted(i, side="right")
        stamps[pos] = data.series[k].origins[i - (ends[k-1] if k else 0)]

    state = None
    for start in range(0, len(indices), 16):
        ids = indices[start:start+16]
        items = []
        for pos, i in enumerate(ids, start):
            k = ends.searchsorted(i, side="right")
            _require(k < len(data.series) and data.series[k].record.key == keys[k])
            item = rows[i]
            _require((item["dataset"], item["person"], item["visit"]) == keys[k]
                     and item["origin"] == stamps[pos])
            items.append(item if binding is None else dict(x=item["x"], masked=item["masked"]))
        batch = default_collate(items)
        _require(batch["x"].dtype == torch.float32)
        _model(pipeline, model, device)
        # No DataLoader base seed. Resume the generation stream, never reseed
        # per batch. Both contexts must exit before handing control to callers.
        with _execution(device):
            caller = random_state(device)
            try:
                if state is None:
                    with _seeded(None if device == "cpu" else torch.device(device)):
                        state = random_state(device)
                restore_random(state)
                pred = _predict(pipeline, batch, data.stats, history)
                _require(pred.dtype == torch.float32)
                state = random_state(device)
            finally:
                restore_random(caller)
        yield (batch, pred) if binding is None else _Batch(binding, history, ids, pred)


def validation_batches(pipeline, view, *, purpose, expected_split, expected_sample, history, device):
    """Feed directly to participant_stats(view, ...). Pass validation_sample_pin separately."""
    _require(purpose == "validation_frozen" and type(expected_sample) is str
             and validation_sample_pin(view, expected_split=expected_split) == expected_sample)
    yield from _run(pipeline, ValidationRows(view), range(len(view)), history, device)
    _require(validation_sample_pin(view, expected_split=expected_split) == expected_sample)


def outer_batches(pipeline, rows, sample, *, purpose, partition, expected_inputs,
                  expected_sample, history, device):
    """Use outer_sample(...).binding as independent pin. Compatible with paired_batches."""
    _require(purpose == "outer_frozen" and partition in ("test", "holdout")
             and type(rows) is _OuterRows and rows.partition == partition
             and type(sample) is _Sample and type(sample.indices) is tuple
             and all(type(i) is int for i in sample.indices)
             and type(expected_sample) is str and sample.binding == expected_sample
             and sample == outer_sample(rows, expected_inputs=expected_inputs))
    yield from _run(pipeline, rows, sample.indices, history, device, expected_sample)
    _require(sample.binding == expected_sample and input_digest(rows.data) == expected_inputs)
