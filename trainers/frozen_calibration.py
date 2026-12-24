"""One authenticated development replay to produce both directions' frozen policies.

Use a private, dedicated process. Accept neither user-labelled scores nor an
already-built model. Keep policy files private. Record the six returned hashes
independently. A partial directory without a complete receipt is not a release.
"""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re

import torch

from data.windows import Settings
from pipeline.native_data import DEVELOPMENT
from trainers.alarm_policy import PolicyBinding, freeze_policy, load_policy
from trainers.alarm_support import verify_validation_alarms
from trainers.frozen_checkpoint import _load_verified_snapshot
from trainers.native import Plan
from trainers.outer_predict import _execution
from trainers.validation_predictions import predict_validation
from trainers.verified_validation import VerifiedValidation, reverify_validation


def _require(ok):
    if not ok:
        raise ValueError("Frozen warning calibration mismatch")


def _replay_error(result, reference):
    """Compare CPU / accelerator arithmetic at fixed participant support."""
    differences = []
    def compare(left, right):
        _require(len(left) == len(right))
        differences.extend(abs(x-y) for x,y in zip(left, right))
    _require(result["cohorts"].keys() == reference["cohorts"].keys() == DEVELOPMENT)
    for name, r in result["cohorts"].items():
        ref = reference["cohorts"][name]
        _require(r["people"] == ref["people"] and r["windows"] == ref["windows"])
        for field in ("mae", "rmse"):
            compare(r[field], ref[field])
    compare(result["rmse"], reference["rmse"])
    compare([result["score"]], [reference["score"]])
    # A thousandth of a mg/dL is below displayed precision. Reconcile any
    # larger discrepancy before allowing it into the threshold calculation.
    _require(all(math.isfinite(x) and x <= .001 for x in differences))
    bce = [abs(x-y) for x,y in zip(result["alarm_bce"], reference["alarm_bce"], strict=True)]
    _require(len(bce) == 2 and all(math.isfinite(x) and x <= .00001 for x in bce))
    return dict(max_glucose_delta=max(differences), max_bce_delta=max(bce))


def calibrate_snapshot(snapshot, verified, destination, *, purpose, plan, latest_sha256,
                       best_sha256, package_sha256, split, inputs, train_windows,
                       validation_windows, update, best_update, validation_digest, device="cpu"):
    """Calibrate the approved native run on unperturbed validation exclusively.

    Input identities and checkpoint hashes are independently pinned. Invoke once
    after the model choice is frozen. The output report contains aggregates only.
    """
    _require(purpose == "validation_frozen" and type(verified) is VerifiedValidation)
    _require(type(plan) is Plan and plan.architecture == "native" and plan.optimize_alarms)
    _require(all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                 for v in (latest_sha256, best_sha256, package_sha256, split, inputs,
                           validation_digest)))
    _require(verified.original_inputs == verified.checkpoint_inputs == inputs
             and verified.validation_digest == validation_digest)
    val = verified.validation
    _require(val.cfg == Settings())
    reverify_validation(val, validation_digest)
    dest = Path(destination)
    _require(not dest.exists() and not dest.is_symlink() and dest.parent.is_dir())
    model = _load_verified_snapshot(
        snapshot, val, plan=plan, package_sha256=package_sha256, split=split,
        inputs=inputs, train_windows=train_windows, validation_windows=validation_windows,
        update=update, best_update=best_update, expected=DEVELOPMENT,
        pins=(latest_sha256, best_sha256))
    # The loader established equality with the embedded best record.
    payload = (Path(snapshot)/"best.pt").read_bytes()
    _require(sha256(payload).hexdigest() == best_sha256)
    reference = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)["report"]
    del payload
    with _execution(device), torch.no_grad():
        output = predict_validation(model.to(device), val, expected=DEVELOPMENT,
                                    batch_size=plan.batch_size, alarms=True)
    verify_validation_alarms(val, output, validation_digest=validation_digest)
    error = _replay_error(output.report, reference)
    dest.mkdir(mode=0o700)
    receipts = {}
    for direction in ("low", "high"):
        for budget in (.25, .5, 1.):
            binding = PolicyBinding(package_sha256, best_sha256, validation_digest, split,
                                    best_update, direction, budget)
            name = f"{direction}-{budget:.2f}.json"
            pin = freeze_policy(dest/name, output, binding=binding)
            applied = load_policy(dest/name, expected_sha256=pin, binding=binding)
            receipts[name] = dict(sha256=pin, **asdict(applied))
    return dict(policies=receipts, validation=output.report, replay=error, update=update,
                latest_sha256=latest_sha256, device=device)
