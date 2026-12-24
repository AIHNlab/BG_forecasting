"""Private, three-horizon linear references for the frozen outer Chronos sample.

Use only immutable approved _OuterRows and the unchanged load_linear result.
Supply the artifact SHA256 verified at load time. The model alone cannot
authenticate that pin. Match _predict_linear's batch_size for numerical replay.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re

import numpy as np
import torch

from data.windows import HORIZONS
from pipeline.native_data import DEVELOPMENT
from trainers.frozen_linear import _check
from trainers.linear_batches import glucose_batches
from trainers.native_linear import Linear, _design
from trainers.outer_chronos import _Sample, _checked, outer_sample
from trainers.outer_predict import _ordered, _validate


_MINUTES = (30, 60, 120)
_COLUMNS = tuple(h - 1 for h in HORIZONS)


def _require(ok):
    if not ok:
        raise ValueError("Invalid sampled linear reference")


@dataclass(frozen=True, repr=False)
class _Reference:
    inputs: str
    sample_digest: str
    source: str
    artifact_sha256: str
    minutes: tuple
    predictions: np.ndarray

    @property
    def binding(self):
        a = self.predictions
        dtype = a.dtype.newbyteorder("<")
        header = [self.inputs, self.sample_digest, self.source, self.artifact_sha256,
                  self.minutes, dtype.str, a.shape]
        h = sha256(b"outer-chronos-linear-v1\0")
        h.update(json.dumps(header, separators=(",", ":")).encode())
        h.update(np.ascontiguousarray(a, dtype=dtype).view(np.uint8))
        return h.hexdigest()


@torch.inference_mode()
def linear_sample(model, rows, sample, *, source, expected_inputs, expected_sample_digest,
                  artifact_sha256, batch_size=4096):
    """Return read-only mg/dL columns in sample.indices order. Pin binding separately."""
    _require(type(model) is Linear and source in ("global", "local", "persistence")
             and type(sample) is _Sample and tuple(h*5 for h in HORIZONS) == _MINUTES
             and type(artifact_sha256) is str and re.fullmatch("[0-9a-f]{64}", artifact_sha256))
    _validate(rows, batch_size, model.cfg, model.stats)
    names = set(model.weights) - {"global"}
    _require(names and names <= DEVELOPMENT and all(not w.flags.writeable for w in model.weights.values()))
    _check(model.weights, names)
    if source == "local":
        _require(rows.partition == "test" and rows.cohorts <= names)
    _require(type(expected_sample_digest) is str and sample.binding == expected_sample_digest
             and all(type(i) is int for i in sample.indices)
             and sample == outer_sample(rows, expected_inputs=expected_inputs))

    # The sample is in canonical participant/visit order, not flat row order.
    # Scatter selected rows back to their sample positions after each full block.
    indices = np.asarray(sample.indices, dtype=np.int64)
    order = indices.argsort()
    ordered = indices[order]
    dtype = np.float32 if source == "persistence" else np.float64
    result = np.full((len(indices), 3), np.nan, dtype=dtype)
    batches = glucose_batches(rows.data, batch_size, with_origins=True)
    for batch, span in _ordered(rows, batches):
        lo, hi = ordered.searchsorted([span.start, span.stop])
        if lo == hi:
            continue
        selected = ordered[lo:hi] - span.start
        x = batch["x"][:, -1, 0]
        _require(batch["x"].isfinite().all() and not ((x == -9) | (x == -6)).any())
        if source == "persistence":
            y = x * rows.data.stats.scale[0] + rows.data.stats.mean[0]
            result[order[lo:hi]] = y.numpy()[selected, None]
        else:
            key = "global" if source == "global" else batch["cohort"][0]
            if source == "local":
                _require(all(c == key for c in batch["cohort"]))
            design, _ = _design(batch)
            # Slicing the coefficient matrix first can change BLAS rounding.
            # Unsupported intermediate columns never leave this block.
            values = design @ model.weights[key]
            result[order[lo:hi]] = values[selected[:, None], _COLUMNS]
    _require(np.isfinite(result).all())
    result.flags.writeable = False
    return _Reference(expected_inputs, expected_sample_digest, source, artifact_sha256,
                      _MINUTES, result)


def paired_linear_batches(sample, batches, reference, *, expected_binding, history):
    """Yield (flat indices, Chronos tensor, reference array) for 30/60/120 min.

    Exhaust the iterator before acceptance. The same reference may serve both
    Chronos history lengths when the sample and authenticated inputs agree.
    """
    _require(type(sample) is _Sample and type(reference) is _Reference
             and reference.sample_digest == sample.binding and reference.inputs == sample.inputs
             and reference.minutes == _MINUTES and not reference.predictions.flags.writeable
             and reference.predictions.shape == (len(sample.indices), 3)
             and type(expected_binding) is str and reference.binding == expected_binding)
    start = 0
    for batch in _checked(sample, batches, history):
        stop = start + len(batch.indices)
        yield batch.indices, batch.predictions[:, _COLUMNS], reference.predictions[start:stop]
        start = stop
