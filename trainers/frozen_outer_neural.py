"""Private, post-freeze native inference for one independently approved partition.

The caller must authenticate the approval manifest, development pack, policy,
source package and outer source/visit inventory before entry. Keep the snapshot,
verified validation and ordered rows immutable. No authorization, calibration,
threshold application or warning scoring occurs here. Never log private results.
"""
from dataclasses import dataclass
import re

from data.windows import Settings
from pipeline.native_data import DEVELOPMENT
from trainers.alarm_policy import PolicyBinding, load_policy
from trainers.frozen_checkpoint import _load_verified_snapshot
from trainers.frozen_outer_points import _FrozenPoints, _bind_points
from trainers.native import Plan
from trainers.native_run import input_digest
from trainers.outer_alarms import alarm_prediction_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _Output, _predict_outer
from trainers.verified_validation import VerifiedValidation, reverify_validation


@dataclass(frozen=True, repr=False)
class _BoundPrediction:
    output: _Output
    prediction_sha256: str
    binding: PolicyBinding
    policy_sha256: str
    points: _FrozenPoints


def _require(ok):
    if not ok:
        raise ValueError("Frozen outer neural identity mismatch")


def predict_frozen_outer(snapshot, verified, rows, *, purpose, partition, plan,
                         latest_sha256, best_sha256, package_sha256, split, inputs,
                         train_windows, validation_windows, update, best_update,
                         validation_digest, outer_inputs, binding, policy_path,
                         policy_sha256, batch_size=32, device="cpu"):
    """Verify a closed segment and produce its private, bound native predictions.

    Require purpose="outer_frozen" and partition="test" or "holdout". All pins
    come from independent approval. inputs is the ordered development pair hash.
    PolicyBinding.validation_input_digest must equal the separately retained
    VerifiedValidation.validation_digest. outer_inputs is input_digest(rows.data).
    Supply one frozen policy as the identity anchor. Keep prediction_sha256
    independently for subsequent verification of both directions. Only policies
    with the same validated run identity may use those predictions.
    points shares output.predictions. Pin points.prediction_sha256 separately
    for point-only comparisons, including stress and grid analyses.
    """
    _require(purpose == "outer_frozen" and partition in ("test", "holdout")
             and type(rows) is _OuterRows and rows.partition == partition
             and type(verified) is VerifiedValidation and type(binding) is PolicyBinding)
    _require(type(plan) is Plan and plan.architecture == "native" and plan.optimize_alarms
             and type(update) is int and type(best_update) is int
             and 0 < best_update <= update <= plan.max_updates)
    _require(all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                 for v in (latest_sha256, best_sha256, package_sha256, split, inputs,
                           validation_digest, outer_inputs, policy_sha256)))
    _require((binding.package_sha256, binding.checkpoint_sha256, binding.selected_update,
              binding.split_digest, binding.validation_input_digest)
             == (package_sha256, best_sha256, best_update, split, validation_digest))
    _require(verified.original_inputs == verified.checkpoint_inputs == inputs
             and verified.validation_digest == validation_digest)
    validation = verified.validation
    reverify_validation(validation, validation_digest)
    _require(validation.cfg == Settings() and rows.settings == validation.cfg
             and rows.data.stats.state() == validation.stats.state())
    load_policy(policy_path, expected_sha256=policy_sha256, binding=binding)
    model = _load_verified_snapshot(
        snapshot, validation, plan=plan, package_sha256=package_sha256, split=split,
        inputs=inputs, train_windows=train_windows, validation_windows=validation_windows,
        update=update, best_update=best_update, expected=DEVELOPMENT,
        pins=(latest_sha256, best_sha256))
    _require(input_digest(rows.data) == outer_inputs)
    output = _predict_outer(model, rows, plan=plan, settings=validation.cfg,
                            stats=validation.stats.state(), batch_size=batch_size,
                            device=device, retain=True)
    _require(output.heads is not None and input_digest(rows.data) == outer_inputs)
    digest = alarm_prediction_digest(
        rows, forecasts=output.predictions, low=output.heads["low"], high=output.heads["high"],
        package_sha256=package_sha256, checkpoint_sha256=best_sha256,
        selected_update=best_update, split_digest=split,
        validation_input_digest=verified.validation_digest)
    points = _bind_points(
        output, len(rows), partition=partition, plan=plan, settings=Settings(),
        latest_sha256=latest_sha256, best_sha256=best_sha256,
        package_sha256=package_sha256, split=split, inputs=inputs, train_windows=train_windows,
        validation_windows=validation_windows, update=update, best_update=best_update,
        validation_digest=validation_digest, outer_inputs=outer_inputs,
        batch_size=batch_size, device=device)
    return _BoundPrediction(output, digest, binding, policy_sha256, points)
