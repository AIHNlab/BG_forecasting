"""Private descriptive full-partition points. No authorization or selection.

Caller authenticates the approved source, split, artifact, frozen training
scaler and outer manifest independently. Retain input_digest(rows.data) and
outer_support_pin(rows, partition=...) before inference. Keep rows immutable.
Never log predictions, participant records or private pins.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re

import numpy as np

from pipeline.native_data import DEVELOPMENT
from trainers.frozen_linear import load_linear
from trainers.native_run import input_digest
from trainers.outer_family import _pin, outer_support_pin
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _predict_linear
from trainers.paired_rmse import _index
from trainers.verified_validation import _scaler


def _require(ok):
    if not ok:
        raise ValueError("Frozen outer linear identity mismatch")


@dataclass(frozen=True, repr=False)
class _LinearBinding:
    partition: str
    source: str
    batch_size: int
    artifact_sha256: str
    split: str
    inputs: str
    fit_source: str
    scaler_sha256: str
    outer_inputs: str
    support_sha256: str
    outer_windows: int
    minutes: tuple = (30, 60, 120)

    def digest(self, values):
        dtype = np.dtype("<f4" if self.source == "persistence" else "<f8")
        _require(type(values) is np.ndarray and values.shape == (self.outer_windows, 3)
                 and values.dtype.newbyteorder("<") == dtype and not values.flags.writeable)
        h = sha256(b"frozen-outer-linear-v1\0")
        h.update(json.dumps([asdict(self), dtype.str], sort_keys=True,
                            separators=(",", ":")).encode())
        for start in range(0, len(values), 8192):
            block = np.ascontiguousarray(values[start:start+8192], dtype=dtype)
            _require(np.isfinite(block).all())
            h.update(block.view(np.uint8))
        return h.hexdigest()


@dataclass(frozen=True, repr=False)
class _LinearPoints:
    report: dict
    participants: tuple
    predictions: np.ndarray
    binding: _LinearBinding
    prediction_sha256: str

    def reverify(self, expected_sha256):
        """Recheck the point array and identity, excluding derived summaries."""
        _require(type(expected_sha256) is str and type(self.binding) is _LinearBinding
                 and self.prediction_sha256 == expected_sha256 == self.binding.digest(self.predictions))


def predict_frozen_outer_linear(path, rows, *, purpose, partition, source, artifact_sha256,
                                split, inputs, fit_source, scaler_sha256, outer_inputs,
                                support_sha256, batch_size=4096):
    """Return read-only [N,3] mg/dL points. Retain prediction_sha256 separately.

    inputs and fit_source match freeze_linear's development pair and source
    hashes. source chooses global, persistence or test-only local regression.
    Require the frozen artifact for every method, including persistence.
    """
    _require(purpose == "outer_frozen" and partition in ("test", "holdout")
             and type(rows) is _OuterRows and rows.partition == partition
             and type(source) is str and source in ("global", "local", "persistence")
             and (source != "local" or partition == "test")
             and type(batch_size) is int and batch_size > 0)
    _require(all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                 for v in (artifact_sha256, split, inputs, fit_source, scaler_sha256,
                           outer_inputs, support_sha256)))
    _require(_scaler(rows.data.stats) == scaler_sha256
             and input_digest(rows.data) == outer_inputs
             and outer_support_pin(rows, partition=partition) == support_sha256)
    model = load_linear(path, expected_sha256=artifact_sha256, cfg=rows.settings,
                        stats=rows.data.stats.state(), cohorts=DEVELOPMENT,
                        split=split, inputs=inputs, source=fit_source)
    output = _predict_linear(model, rows, source=source, batch_size=batch_size, retain=True)
    support = {k: v[:2] for k, v in _index(output.participants).items()}
    _require(_pin(partition, support) == support_sha256 and input_digest(rows.data) == outer_inputs
             and _scaler(rows.data.stats) == scaler_sha256)
    binding = _LinearBinding(partition, source, batch_size, artifact_sha256, split, inputs,
                             fit_source, scaler_sha256, outer_inputs, support_sha256, len(rows))
    return _LinearPoints(output.report, tuple(output.participants), output.predictions,
                         binding, binding.digest(output.predictions))
