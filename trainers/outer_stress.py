"""Private outer point contrasts. Never log the participant mapping.

Caller verifies the approval, source package and outer inventory independently,
supplies the original inference batch size and backend for comparison with
_PointBinding, and holds all inputs immutable. No threshold or model selection.
"""
from dataclasses import dataclass

import numpy as np
import torch

from data.windows import Settings
from pipeline.native_data import DEVELOPMENT
from trainers.frozen_checkpoint import _load_verified_snapshot
from trainers.frozen_outer_points import _FrozenPoints, _PointBinding
from trainers.native import Plan, forward
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows, _require
from trainers.outer_perturbations import perturbation_batches
from trainers.outer_predict import _check_model, _cpu_output, _execution, _ordered, _validate
from trainers.paired_rmse import HORIZONS
from trainers.validation_perturbations import SCENARIOS
from trainers.verified_validation import VerifiedValidation, reverify_validation


@dataclass(frozen=True)
class PairedErrors:
    count: int
    original_sse: float
    disturbed_sse: float


@dataclass(frozen=True, repr=False)
class StressResult:
    partition: str
    scenario: str
    prediction_sha256: str
    origins: int
    changed_origins: int
    # Both maps include zero-support entries, keyed by cohort, person, minutes.
    all_rows: dict
    changed_rows: dict


def _add(totals, batch, base, disturbed, changed):
    """One shared measured mask for the pair. Pool visits before any ratios."""
    columns = [h // 5 - 1 for h in HORIZONS]
    truth = batch["future"].numpy()[:, columns].astype(np.float64)
    offsets = batch["offsets"].numpy()[:, columns]
    measured = np.isfinite(truth)
    _require(not np.isinf(truth).any() and np.array_equal(~measured, np.isnan(offsets))
             and (np.abs(offsets[measured]) <= 120).all())
    errors = np.stack([np.square(values[:, columns] - truth)
                       for values in (base, disturbed)], axis=-1)
    # Keep only two sets of three [count, original SSE, disturbed SSE] triples
    # per participant. Batches can cross both visits and people.
    keys = list(zip(batch["cohort"], batch["person"]))
    start = 0
    while start < len(keys):
        key = keys[start]
        end = start + 1
        while end < len(keys) and keys[end] == key:
            end += 1
        if key not in totals:
            totals[key] = np.zeros((2, len(columns), 3), dtype=np.float64)
        mask = measured[start:end]
        for dst, keep in zip(totals[key], (mask, mask & changed[start:end, None])):
            dst[:, 0] += keep.sum(axis=0)
            dst[:, 1:] += np.where(keep[..., None], errors[start:end], 0.).sum(axis=0)
        start = end


def _report(totals, subset):
    return {(cohort, person, h): PairedErrors(int(n), float(a), float(b))
            for (cohort, person), sums in totals.items()
            for h, (n, a, b) in zip(HORIZONS, sums[subset])}


@torch.inference_mode()
def frozen_stress(snapshot, verified, rows, points, *, purpose, partition, scenario,
                  prediction_sha256, package_sha256, outer_inputs, batch_size, device="cpu"):
    """Run one frozen native perturbation against independently pinned points.

    Use the original canonical batches even for a single changed row. Native
    inference is row independent. Reuse pinned values for identical inputs.
    changed_origins counts inputs even if no forecast horizon was measured.
    """
    _require(purpose == "outer_frozen" and partition in ("test", "holdout")
             and type(scenario) is str and scenario in SCENARIOS
             and type(points) is _FrozenPoints and type(points.binding) is _PointBinding
             and type(rows) is _OuterRows and type(verified) is VerifiedValidation)
    points.reverify(prediction_sha256)
    b = points.binding
    _require(b.partition == partition == rows.partition and len(rows) == b.outer_windows
             and b.batch_size == batch_size and b.device == device
             and type(b.plan) is Plan and b.plan.architecture == "native"
             and b.update <= b.plan.max_updates and b.settings == Settings()
             and b.package_sha256 == package_sha256 and b.outer_inputs == outer_inputs
             and points.predictions.dtype == np.float32 and not points.predictions.flags.writeable
             and verified.original_inputs == verified.checkpoint_inputs == b.inputs
             and verified.validation_digest == b.validation_digest)
    validation = verified.validation
    reverify_validation(validation, b.validation_digest)
    _require(validation.cfg == b.settings)
    _validate(rows, batch_size, b.settings, validation.stats.state())
    # The generator authenticates the original rows and digest before yielding.
    def batches():
        for p in perturbation_batches(rows, scenario, expected_inputs=b.outer_inputs,
                                      batch_size=batch_size):
            _require(p.partition == partition and p.scenario == scenario)
            yield dict(p.batch, changed=p.changed, span=p.span)

    totals = {}
    changed_count = 0
    model = _load_verified_snapshot(
        snapshot, validation, plan=b.plan, package_sha256=b.package_sha256, split=b.split,
        inputs=b.inputs, train_windows=b.train_windows, validation_windows=b.validation_windows,
        update=b.update, best_update=b.best_update, expected=DEVELOPMENT,
        pins=(b.latest_sha256, b.best_sha256))
    with _execution(device):
        _check_model(model, rows.data, b.plan, device)
        if device != "cpu":
            model.to(device)
        for batch, span in _ordered(rows, batches()):
            n = span.stop - span.start
            mask = batch.pop("changed")
            _require(batch.pop("span") == span and n == min(batch_size, len(rows)-span.start)
                     and mask.dtype == torch.bool and mask.shape == (n,))
            changed = mask.numpy()
            changed_count += int(changed.sum())
            base = points.predictions[span]
            disturbed = base
            if changed.any():
                inputs = dict(batch, x=batch["x"].to(device))
                point = _cpu_output(forward(model, inputs)[1], (n, 24), device)
                stats = rows.data.stats
                values = point * stats.scale[0] + stats.mean[0]
                _require(values.dtype == torch.float32 and values.isfinite().all())
                disturbed = np.where(changed[:, None], values.numpy(), base)
            _add(totals, batch, base, disturbed, changed)
    points.reverify(prediction_sha256)
    _require(input_digest(rows.data) == outer_inputs)
    return StressResult(partition, scenario, prediction_sha256, len(rows), changed_count,
                        _report(totals, 0), _report(totals, 1))
