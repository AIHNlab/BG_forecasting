"""Private companion to point_store. No inference, calibration or policy selection.

Use a trusted private directory. Authenticate rows, model, plan and policy
upstream. Keep all pins independently and keep objects immutable. The file
contains a version, four binary SHA256 pins, then low and high float64 vectors.
Load points separately with load_points. Downstream recount and alarm checks
remain mandatory.
"""
from hashlib import sha256
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

import numpy as np

from data.windows import Settings
from trainers.alarm_policy import PolicyBinding, load_policy
from trainers.frozen_outer_neural import _BoundPrediction
from trainers.frozen_outer_points import _FrozenPoints
from trainers.native import Plan
from trainers.native_run import input_digest
from trainers.outer_alarms import alarm_prediction_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _Output
from trainers.point_store import _header, _pin, _typed


_ERROR = "Invalid or unavailable private alarm artifact"
_ORDER = ("low", "high")


def _require(ok):
    if not ok:
        raise ValueError(_ERROR)


def _identity(points, rows, partition, plan, binding, policy_path, expected_policy_sha256,
              expected_prediction_sha256, expected_point_sha256, expected_point_artifact_sha256):
    pins = (expected_point_artifact_sha256, expected_point_sha256,
            expected_policy_sha256, expected_prediction_sha256)
    for pin in pins:
        _pin(pin)
    _require(type(points) is _FrozenPoints and type(rows) is _OuterRows
             and type(partition) is str and partition in ("test", "holdout"))
    # The point pin alone does not cover participant statistics or cached reports.
    digest = sha256(_header(points, expected_point_sha256))
    digest.update(memoryview(points.predictions).cast("B"))
    _require(digest.hexdigest() == expected_point_artifact_sha256 and "alarm_bce" not in points.report)
    b = points.binding
    _typed(plan, Plan)
    _typed(binding, PolicyBinding)
    _require(plan == b.plan and plan.architecture == "native" and plan.optimize_alarms
             and b.partition == rows.partition == partition and b.outer_windows == len(rows)
             and b.settings == rows.settings == Settings()
             and type(rows.data.withhold) is list and not rows.data.withhold
             and b.outer_inputs == input_digest(rows.data)
             and (b.package_sha256, b.best_sha256, b.best_update, b.split, b.validation_digest)
             == (binding.package_sha256, binding.checkpoint_sha256, binding.selected_update,
                 binding.split_digest, binding.validation_input_digest))
    load_policy(policy_path, expected_sha256=expected_policy_sha256, binding=binding)
    return b"BGHEAD01" + b"".join(bytes.fromhex(pin) for pin in pins)


def _verify(rows, points, heads, expected):
    _require(type(heads) is dict and set(heads) == set(_ORDER))
    for key in _ORDER:
        a = heads[key]
        _require(type(a) is np.ndarray and a.dtype == np.dtype("<f8")
                 and a.shape == (len(rows),) and a.flags.c_contiguous and not a.flags.writeable)
    b = points.binding
    actual = alarm_prediction_digest(
        rows, forecasts=points.predictions, low=heads["low"], high=heads["high"],
        package_sha256=b.package_sha256, checkpoint_sha256=b.best_sha256,
        selected_update=b.best_update, split_digest=b.split, validation_input_digest=b.validation_digest)
    _require(actual == expected)


def save_alarm_heads(path, bound, *, rows, partition, plan, binding, policy_path,
                     expected_policy_sha256, expected_prediction_sha256,
                     expected_point_sha256, expected_point_artifact_sha256):
    """After save_points, publish once and return the separate head artifact SHA256."""
    try:
        _require(type(bound) is _BoundPrediction and type(bound.output) is _Output)
        _typed(bound.binding, PolicyBinding)
        _pin(bound.prediction_sha256)
        _pin(bound.policy_sha256)
        _require(bound.binding == binding
                 and bound.prediction_sha256 == expected_prediction_sha256
                 and bound.policy_sha256 == expected_policy_sha256)
        points, out = bound.points, bound.output
        header = _identity(points, rows, partition, plan, binding, policy_path, expected_policy_sha256,
                           expected_prediction_sha256, expected_point_sha256, expected_point_artifact_sha256)
        _require(out.predictions is points.predictions
                 and out.report == dict(points.report, alarm_bce=None)
                 and out.participants == list(points.participants))
        _verify(rows, points, out.heads, expected_prediction_sha256)
        digest = sha256(header)
        with NamedTemporaryFile(dir=Path(path).parent) as stream:
            os.fchmod(stream.fileno(), 0o600)
            _require(stream.write(header) == len(header))
            for key in _ORDER:
                block = memoryview(out.heads[key]).cast("B")
                digest.update(block)
                _require(stream.write(block) == len(block))
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
        return digest.hexdigest()
    except FileExistsError:
        raise FileExistsError("Alarm artifact already exists") from None
    except Exception:
        raise ValueError(_ERROR) from None


def load_alarm_heads(path, points, *, rows, partition, plan, binding, policy_path,
                     expected_policy_sha256, expected_prediction_sha256,
                     expected_point_sha256, expected_point_artifact_sha256,
                     expected_artifact_sha256):
    """Restore the original policy anchor and alias the already verified point array."""
    try:
        _pin(expected_artifact_sha256)
        header = _identity(points, rows, partition, plan, binding, policy_path, expected_policy_sha256,
                           expected_prediction_sha256, expected_point_sha256, expected_point_artifact_sha256)
        size = len(rows) * 16
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            _require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                     and info.st_uid == os.getuid() and info.st_size == len(header) + size
                     and stream.read(len(header)) == header)
            raw = stream.read(size)
            _require(len(raw) == size and not stream.read(1))
        digest = sha256(header)
        digest.update(raw)
        _require(digest.hexdigest() == expected_artifact_sha256)
        heads = dict(zip(_ORDER, np.frombuffer(raw, dtype="<f8").reshape(2, len(rows))))
        _verify(rows, points, heads, expected_prediction_sha256)
        output = _Output(dict(points.report, alarm_bce=None), list(points.participants),
                         points.predictions, heads)
        return _BoundPrediction(output, expected_prediction_sha256, binding, expected_policy_sha256, points)
    except Exception:
        raise ValueError(_ERROR) from None
