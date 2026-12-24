"""Private point receipt for one locked outer Chronos stream.

Before calling, independently authenticate the loaded pipeline and weights,
source manifest, runtime and device, and approve the outer inputs and sample.
Only the revision and weight digest are fixed here. Runtime and source pins
are attestations by the caller. Retain prediction_sha256 independently.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re

import numpy as np
import torch

from trainers.chronos_locked import outer_batches
from trainers.outer_chronos import _Sample, _checked
from trainers.outer_forecasts import _OuterRows


MODEL_REVISION = "ad294eaacead15db499b740ea4122266dd2a81a2"
WEIGHTS_SHA256 = "44a2eef44aa13d9048a625ea289beb1ea5d709d7b2044f72134c974132644bf2"


def _require(ok):
    if not ok:
        raise ValueError("Invalid frozen Chronos receipt or stream")


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _header(sample, partition, history, binding, model_revision, weights_sha256,
            source_sha256, environment_sha256, device):
    _require(type(sample) is _Sample and type(partition) is str
             and partition in ("test", "holdout") and type(sample.partition) is str
             and sample.partition == partition and type(history) is int and history in (512, 6)
             and type(device) is str and device in ("cpu", "cuda:0")
             and type(model_revision) is str and model_revision == MODEL_REVISION
             and all(_pin(p) for p in (weights_sha256, source_sha256, environment_sha256,
                                       binding, sample.inputs, sample.settings_pin))
             and weights_sha256 == WEIGHTS_SHA256)
    ids = sample.indices
    _require(type(ids) is tuple and ids
             and all(type(n) is int for n in (sample.people, sample.eligible_people,
                                               sample.population))
             and 0 < sample.eligible_people <= sample.people
             and sample.eligible_people <= len(ids) <= 128 * sample.eligible_people
             and all(type(i) is int and 0 <= i < sample.population <= 2**63-1 for i in ids)
             and len(set(ids)) == len(ids) and sample.binding == binding)
    # Binding includes the ordered indices. Global numeric sorting would break
    # the canonical participant/visit order and change Monte Carlo draws.
    fields = [partition, history, binding, model_revision, weights_sha256,
              source_sha256, environment_sha256, device, len(ids), 24, "<f4"]
    return b"outer-chronos-receipt-v1\0" + json.dumps(fields, separators=(",", ":")).encode()


def _digest(header, values):
    h = sha256(header)
    h.update(values.astype("<f4", copy=False).view(np.uint8))
    return h.hexdigest()


@dataclass(frozen=True, repr=False, eq=False)
class FrozenChronos:
    partition: str
    history: int
    binding: str
    model_revision: str
    weights_sha256: str
    source_sha256: str
    environment_sha256: str
    device: str
    predictions: np.ndarray
    prediction_sha256: str

    def reverify(self, sample, *, expected_sha256):
        """Raise ValueError on mismatch with the independently saved receipt pin."""
        _require(_pin(expected_sha256) and _pin(self.prediction_sha256)
                 and expected_sha256 == self.prediction_sha256)
        header = _header(sample, self.partition, self.history, self.binding,
                         self.model_revision, self.weights_sha256, self.source_sha256,
                         self.environment_sha256, self.device)
        a = self.predictions
        _require(type(a) is np.ndarray and a.shape == (len(sample.indices), 24)
                 and a.dtype == np.float32 and a.flags.c_contiguous and not a.flags.writeable
                 and np.isfinite(a).all() and _digest(header, a) == expected_sha256)


def freeze_chronos(pipeline, rows, sample, *, purpose, partition, expected_inputs,
                   expected_sample, history, device, model_revision, weights_sha256,
                   source_sha256, environment_sha256):
    """Consume exactly one locked outer run. Never supply validation rows."""
    _require(type(purpose) is str and purpose == "outer_frozen"
             and type(rows) is _OuterRows and type(sample) is _Sample
             and _pin(expected_inputs) and type(sample.inputs) is str
             and expected_inputs == sample.inputs)
    fields = (partition, history, expected_sample, model_revision, weights_sha256,
              source_sha256, environment_sha256, device)
    header = _header(sample, *fields)
    _require(rows.partition == partition and len(rows) == sample.population)
    batches = outer_batches(pipeline, rows, sample, purpose=purpose, partition=partition,
                            expected_inputs=expected_inputs, expected_sample=expected_sample,
                            history=history, device=device)
    n = len(sample.indices)
    values = np.empty((n, 24), dtype=np.float32)
    cursor = 0
    # Exhaust both generators, including their post-yield identity checks.
    for batch in _checked(sample, batches, history):
        size = min(16, n - cursor)
        _require(type(batch.history) is int and type(batch.binding) is str
                 and len(batch.indices) == size and batch.predictions.dtype == torch.float32)
        values[cursor:cursor+size] = batch.predictions.detach().numpy()
        cursor += size
    _require(cursor == n)
    # Immutable bytes backing prevents re-enabling WRITEABLE or aliasing a tensor.
    points = np.frombuffer(values.tobytes(), dtype=np.float32).reshape(n, 24)
    receipt = FrozenChronos(*fields, points, _digest(header, points))
    receipt.reverify(sample, expected_sha256=receipt.prediction_sha256)
    return receipt
