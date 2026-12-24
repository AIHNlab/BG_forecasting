"""Post-freeze point replay for one approved immutable outer partition.

The caller authenticates the approval manifest, training source package, pack,
split and outer visit/content inventory independently. Keep all rows private.
Pin prediction_sha256 externally at production. This is an identity-bound
SHA256 digest, not a digital signature or authorization to evaluate.
"""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import re

import numpy as np
import torch

from data.windows import Settings
from pipeline.native_data import DEVELOPMENT
from trainers.frozen_checkpoint import _load_verified_snapshot
from trainers.native import Plan
from trainers.native_run import input_digest
from trainers.outer_chronos import full_prediction_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _check_model, _check_timexer_plan, _execution, _neural_pass, _validate
from trainers.verified_validation import VerifiedValidation, reverify_validation


def _require(ok):
    if not ok:
        raise ValueError("Frozen outer point identity mismatch")


@dataclass(frozen=True, repr=False)
class _PointBinding:
    partition: str
    plan: Plan
    settings: Settings
    latest_sha256: str
    best_sha256: str
    package_sha256: str
    split: str
    inputs: str
    train_windows: int
    validation_windows: int
    update: int
    best_update: int
    validation_digest: str
    outer_inputs: str
    outer_windows: int
    array_sha256: str
    batch_size: int
    device: str

    def digest(self):
        raw = json.dumps(asdict(self), allow_nan=False, sort_keys=True, separators=(",", ":"))
        return sha256(b"frozen-outer-points-v2\0" + raw.encode()).hexdigest()


@dataclass(frozen=True, repr=False)
class _FrozenPoints:
    report: dict
    participants: tuple
    predictions: np.ndarray
    binding: _PointBinding
    prediction_sha256: str

    def reverify(self, expected_sha256):
        """Check private points and run identity against the independently kept pin."""
        _require(type(expected_sha256) is str
                 and expected_sha256 == self.prediction_sha256 == self.binding.digest()
                 and self.predictions.shape == (self.binding.outer_windows, 24)
                 and full_prediction_digest(self.predictions, expected_inputs=self.binding.outer_inputs)
                 == self.binding.array_sha256)


def predict_frozen_points(snapshot, verified, rows, *, purpose, partition, plan,
                          latest_sha256, best_sha256, package_sha256, split, inputs,
                          train_windows, validation_windows, update, best_update,
                          validation_digest, outer_inputs, batch_size=32, device="cpu"):
    """Require outer_frozen purpose and an independently pinned closed segment.

    Pass the exact Plan to both read_verified_validation and this operation.
    For LSTM construct _OuterRows from lstm_windows with the corresponding
    zero-mask settings. inputs pins the ordered train/validation pair and
    outer_inputs pins input_digest(rows.data). After reverify, binding.array_sha256
    is the full-population digest for outer_chronos.paired_batches.
    """
    _require(type(purpose) is str and purpose == "outer_frozen"
             and type(partition) is str and partition in ("test", "holdout")
             and type(rows) is _OuterRows and rows.partition == partition
             and type(verified) is VerifiedValidation and type(plan) is Plan
             and type(plan.architecture) is str
             and plan.architecture in ("native", "matched", "lstm", "timexer"))
    if plan.architecture == "timexer":
        _check_timexer_plan(plan)
    _require(all(type(n) is int and n > 0 for n in
                 (train_windows, validation_windows, update, best_update))
             and best_update <= update <= plan.max_updates)
    _require(all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                 for v in (latest_sha256, best_sha256, package_sha256, split, inputs,
                           validation_digest, outer_inputs)))
    _require(verified.original_inputs == verified.checkpoint_inputs == inputs
             and verified.validation_digest == validation_digest)
    validation = verified.validation
    reverify_validation(validation, validation_digest)
    settings = Settings()
    if plan.architecture == "lstm":
        settings = replace(settings, mask_probability=0.)
    _require(validation.cfg == settings)
    _validate(rows, batch_size, settings, validation.stats.state())
    _require(input_digest(rows.data) == outer_inputs)
    model = _load_verified_snapshot(
        snapshot, validation, plan=plan, package_sha256=package_sha256, split=split,
        inputs=inputs, train_windows=train_windows, validation_windows=validation_windows,
        update=update, best_update=best_update, expected=DEVELOPMENT,
        pins=(latest_sha256, best_sha256))

    # The newly loaded model never escapes. Keep the real plan for every
    # check, but skip all sigmoid processing even for a trained native head.
    with torch.inference_mode(), _execution(device):
        trained = _check_model(model, rows.data, plan, device)
        _require(plan.architecture != "timexer" or trained is False)
        if device != "cpu":
            model.to(device)
        output = _neural_pass(model, rows, settings, batch_size, retain=True,
                              trained=False, device=device)
    _require(output.heads is None and input_digest(rows.data) == outer_inputs)
    return _bind_points(
        output, len(rows), partition=partition, plan=plan, settings=settings,
        latest_sha256=latest_sha256, best_sha256=best_sha256,
        package_sha256=package_sha256, split=split, inputs=inputs, train_windows=train_windows,
        validation_windows=validation_windows, update=update, best_update=best_update,
        validation_digest=validation_digest, outer_inputs=outer_inputs,
        batch_size=batch_size, device=device)


def _bind_points(output, outer_windows, *, partition, plan, settings,
                 latest_sha256, best_sha256, package_sha256,
                 split, inputs, train_windows, validation_windows, update, best_update,
                 validation_digest, outer_inputs, batch_size, device):
    """Bind the existing forecast buffer after either verified inference path."""
    _require(output.report["alarm_bce"] is None and type(output.predictions) is np.ndarray
             and output.predictions.shape == (outer_windows, 24)
             and output.predictions.dtype == np.float32 and not output.predictions.flags.writeable)
    array_sha256 = full_prediction_digest(output.predictions, expected_inputs=outer_inputs)
    binding = _PointBinding(partition, plan, settings, latest_sha256, best_sha256, package_sha256,
                            split, inputs, train_windows, validation_windows, update, best_update,
                            validation_digest, outer_inputs, outer_windows, array_sha256,
                            batch_size, device)
    report = {k: v for k, v in output.report.items() if k != "alarm_bce"}
    return _FrozenPoints(report, tuple(output.participants), output.predictions, binding, binding.digest())
