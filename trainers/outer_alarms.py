"""Private CPU alarm pairing on one already authenticated outer partition.

The caller verifies the primary checkpoint, split, scaler and full outer manifest
before constructing _OuterRows. At inference, check emitted recording keys and
origins against rows in order (shuffle=False), then retain alarm_prediction_digest
independently. A digest cannot establish how the predictions were produced.
Keep rows and arrays immutable. Only aggregate alarm_report output may leave
the private evaluation context. This module never selects a cutoff.
"""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import re
from types import SimpleNamespace

import numpy as np

from trainers.alarm_policy import PolicyBinding, load_policy
from trainers.native_events import evaluate_events
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.validation_predictions import _visits


def _require(ok):
    if not ok:
        raise ValueError("Invalid outer warning inputs or frozen policy identity")


def _pin(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def alarm_prediction_digest(rows, *, forecasts, low, high, package_sha256,
                            checkpoint_sha256, selected_update, split_digest, validation_input_digest):
    """Bind both directions to canonical visit/origin order and exact output bytes.

    forecasts: [N,24] mg/dL. low and high: [N] sigmoid probabilities.
    N includes every eligible origin, even where future labels are missing.
    Supply the independently verified validation digest at inference. This
    v2 pin covers one validated run across all alarm directions and budgets.
    Prior v1 pins lacked validation identity and cannot be reused.
    """
    _require(type(rows) is _OuterRows and type(selected_update) is int and selected_update > 0)
    rows._check()
    for pin in (package_sha256, checkpoint_sha256, split_digest, validation_input_digest):
        _pin(pin)
    # input_digest includes ordered source/year, person, visit, measured
    # timestamps, origins, reference values, clinical fields, events and gaps.
    header = [rows.partition, package_sha256, checkpoint_sha256, selected_update,
              split_digest, validation_input_digest, input_digest(rows.data),
              asdict(rows.settings), rows.data.stats.state()]
    h = sha256(b"outer-warning-predictions-v2\0")
    h.update(json.dumps(header, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
    n = len(rows)
    for name, a, shape in (("forecasts", forecasts, (n, 24)), ("low", low, (n,)), ("high", high, (n,))):
        _require(type(a) is np.ndarray and a.shape == shape and a.dtype.kind == "f"
                 and a.itemsize in (4, 8) and np.isfinite(a).all())
        if name != "forecasts":
            _require(np.all((a >= 0) & (a <= 1)))
        dtype = a.dtype.newbyteorder("<")
        h.update(f"\0{name}:{dtype.str}:{n}\0".encode())
        h.update(np.ascontiguousarray(a, dtype=dtype).view(np.uint8))
    return h.hexdigest()


def _score_context(rows, groups, prediction_sha256, policy_sha256):
    _pin(prediction_sha256)
    _pin(policy_sha256)
    return (prediction_sha256, policy_sha256, rows.partition, sorted(set(groups)),
            input_digest(rows.data), asdict(rows.settings), rows.data.stats.state())


def _event_digest(event, key, source, context):
    """Bind the scored fields to the authenticated run, policy and visit."""
    event._check_scored()
    payload = [context, key, source, event._receipt]
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    # Reject scores issued before the prediction pin bound validation inputs,
    # even when a caller retains both old pins and skips re-scoring.
    return sha256(b"outer-alarm-event-v2\0" + raw).hexdigest()


def score_outer_alarms(rows, *, forecasts, low, high, expected_prediction_sha256,
                       package_sha256, checkpoint_sha256, selected_update, split_digest,
                       policy_path, expected_policy_sha256, binding, direction, budget,
                       groups, cadence, strict=False, sensitivity=False):
    """Return private source -> recording key -> EventResult for one frozen policy.

    Pass the observed model/split identity separately from the approved binding
    and policy SHA256. Select groups and cadence prospectively. Strict cadence
    and four-reading sensitivity affect reference scoring exactly as in
    validation. forecast_with_confirmation extends forecast confirmation only.
    """
    _require(type(binding) is PolicyBinding and direction in ("low", "high")
             and type(budget) in (int, float) and type(cadence) is int and cadence in (5, 15)
             and type(strict) is bool and type(sensitivity) is bool)
    _require((package_sha256, checkpoint_sha256, selected_update, split_digest, direction, budget)
             == (binding.package_sha256, binding.checkpoint_sha256, binding.selected_update,
                 binding.split_digest, binding.direction, binding.budget))
    _require(isinstance(groups, (list, tuple, set, frozenset)) and groups
             and all(type(g) is str and g.strip() for g in groups))
    _pin(expected_prediction_sha256)
    _pin(expected_policy_sha256)
    policy = load_policy(policy_path, expected_sha256=expected_policy_sha256, binding=binding)
    actual = alarm_prediction_digest(rows, forecasts=forecasts, low=low, high=high,
                                     package_sha256=package_sha256, checkpoint_sha256=checkpoint_sha256,
                                     selected_update=selected_update, split_digest=split_digest,
                                     validation_input_digest=binding.validation_input_digest)
    _require(actual == expected_prediction_sha256)

    context = _score_context(rows, groups, actual, expected_policy_sha256)
    sources = ("head", "forecast", "forecast_with_confirmation")
    results = {source: {} for source in sources}
    offset = 0
    for s in rows.data.series:
        section = slice(offset, offset + len(s.origins))
        offset = section.stop
        if s.record.cadence != cadence:
            continue
        # Bound temporary score arrays to one recording. Preserve the real
        # partition on every Visit and never construct a validation output.
        visits = _visits(SimpleNamespace(series=[s]), forecasts[section],
                         {"low": low[section], "high": high[section]}, include_confirmation=True)
        reference = None
        for source in sources:
            (group, row), = visits[source, direction]
            _require(row.partition == rows.partition and row.scenario is None)
            if group not in groups:
                continue
            scores, threshold = row.scores, 1.
            if source == "head":
                if policy.disabled:
                    scores = np.where(np.isfinite(scores), 0., np.nan)
                else:
                    threshold = policy.cutoff
            event = evaluate_events(row.times_ns, row.glucose, scores, direction=direction,
                                    threshold=threshold, cadence_minutes=cadence,
                                    strict=strict, sensitivity=sensitivity)
            key = (row.cohort, row.person, row.visit)
            _require(key not in results[source] and event.reference_digest
                     and (reference is None or event.reference_digest == reference))
            reference = event.reference_digest
            digest = _event_digest(event, key, source, context)
            results[source][key] = replace(event, _outer_digest=digest)
    _require(offset == len(rows) and results["head"])
    return results
