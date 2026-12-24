"""Private, descriptive monitoring on the original verified validation rows.

Supply VerifiedValidation from read_verified_validation with the same pinned
split and ordered pair as the artifact. Independently retain all identity pins.
Keep inputs immutable. Never log participant records or prediction arrays.
"""
from dataclasses import dataclass

import numpy as np
import torch

from data.windows import HORIZONS, Settings
from pipeline.native_data import DEVELOPMENT
from trainers.frozen_linear import load_linear, reference_batches
from trainers.native_metrics import Metrics
from trainers.origin_stats import ValidationRows, participant_stats
from trainers.outer_predict import _ordered
from trainers.verified_validation import VerifiedValidation, reverify_validation


@dataclass(frozen=True, repr=False)
class ValidationLinearPoints:
    source: str
    minutes: tuple
    validation_digest: str
    artifact_sha256: str
    predictions: np.ndarray
    report: dict
    participants: tuple


def _require(ok):
    if not ok:
        raise ValueError("Invalid frozen validation linear reference")


@torch.inference_mode()
def predict_validation_linear(path, verified, *, source, artifact_sha256, split,
                              inputs, fit_source, validation_digest, batch_size=4096):
    """Return read-only mg/dL predictions in verified.validation index order.

    fit_source is the fitting source SHA256 in freeze_linear's header.
    Retain only 30/60/120 minutes after the original full matrix product.
    Local fits can lack intermediate targets. No interpolation or refit.
    """
    _require(type(verified) is VerifiedValidation and type(source) is str
             and source in ("global", "local", "persistence")
             and type(batch_size) is int and batch_size > 0
             and verified.original_inputs == verified.checkpoint_inputs == inputs
             and verified.validation_digest == validation_digest)
    data = verified.validation
    reverify_validation(data, validation_digest)
    _require(data.cfg == Settings() and not any(
        hasattr(item, key) for item in (data, *data.series)
        for key in ("_chronos_sample", "_chronos_split", "_chronos_support")))
    model = load_linear(path, expected_sha256=artifact_sha256, cfg=data.cfg,
                        stats=data.stats.state(), cohorts=DEVELOPMENT, split=split,
                        inputs=inputs, source=fit_source)

    _require(tuple(HORIZONS) == (6, 12, 24))
    cols = [h - 1 for h in HORIZONS]
    dtype = np.float32 if source == "persistence" else np.float64
    values = np.empty((len(data), len(cols)), dtype=dtype)
    metrics = Metrics()

    def batches():
        for batch, pred in reference_batches(model, data, source=source, batch_size=batch_size):
            yield dict(batch, prediction=pred)

    def pairs():
        # _ordered checks contiguous source identities and timestamps only.
        for batch, span in _ordered(ValidationRows(data), batches()):
            pred = batch.pop("prediction")
            _require(pred.shape == (span.stop - span.start, 24) and pred.device.type == "cpu"
                     and pred.numpy().dtype == dtype and pred[:, cols].isfinite().all())
            values[span] = pred.numpy()[:, cols]
            metrics.add(batch, pred)
            yield batch, pred

    participants = tuple(participant_stats(data, pairs()))
    reverify_validation(data, validation_digest)
    values.flags.writeable = False
    return ValidationLinearPoints(source, (30, 60, 120), validation_digest,
                                  artifact_sha256, values, metrics.report(DEVELOPMENT), participants)
