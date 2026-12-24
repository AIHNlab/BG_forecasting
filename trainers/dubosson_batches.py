"""Aggregate batch comparability audit of two already frozen native outputs.

Use independently authenticated mixed holdout and sensitivity_rows inventories,
including the original membership, and retain each run's three pins separately.
Supply the original arrays from predict_frozen_outer or the verified stores.
Keep all inputs immutable. No inference, fitting, matching or event scoring.
"""
from dataclasses import dataclass, replace

import numpy as np

from data.partitions import HOLDOUT
from data.windows import Settings, Windows
from pipeline.dubosson_sensitivity import _NAME
from pipeline.outer_manifest import _check_series
from trainers.alarm_policy import PolicyBinding, load_policy
from trainers.alarm_store import _verify
from trainers.alarm_support import _reference
from trainers.event_sweep import _issue
from trainers.frozen_outer_points import _FrozenPoints
from trainers.native import Plan
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.point_store import _layout, _pin, _typed
from trainers.validation_predictions import forecast_flags
from trainers.verified_validation import _scaler


@dataclass(frozen=True, repr=False)
class FrozenRun:
    rows: _OuterRows
    points: _FrozenPoints
    heads: dict
    expected_inputs: str
    expected_point_sha256: str
    expected_alarm_sha256: str


def _require(ok):
    if not ok:
        raise ValueError("Inconsistent frozen Dubosson batch inputs")


def _index(run, cohorts, people, plan, scaler):
    _require(type(run) is FrozenRun and type(run.rows) is _OuterRows
             and type(run.points) is _FrozenPoints)
    rows, point = run.rows, run.points
    b = point.binding
    shape, dtype = _layout(_FrozenPoints, b)
    _pin(run.expected_alarm_sha256)
    _pin(run.expected_inputs)
    _require(rows.cohorts == cohorts and rows.partition == b.partition == "holdout"
             and rows.settings == b.settings == Settings() and b.plan == plan
             and _scaler(rows.data.stats) == scaler
             and input_digest(rows.data) == run.expected_inputs == b.outer_inputs
             and type(point.predictions) is np.ndarray and point.predictions.dtype == dtype
             and not point.predictions.flags.writeable and shape == (len(rows), 24))
    point.reverify(run.expected_point_sha256)
    _verify(rows, point, run.heads, run.expected_alarm_sha256)  # includes rows._check()
    visits = {}
    offset = 0
    for s in rows.data.series:
        _check_series(s, "holdout")
        stop = offset + len(s.origins)
        if s.cohort == _NAME:
            visits[s.record.key] = (s, np.arange(offset, stop))
        offset = stop
    _require(offset == len(rows) and len(visits) == len({k[1] for k in visits}) == people)
    return visits


def _difference(a, b):
    diff = np.abs(a.astype(np.float64) - b)
    return dict(count=diff.size, changed=int(np.count_nonzero(diff)),
                mean_abs=float(diff.mean()), max_abs=float(diff.max()))


def _choices(origins, available, direction, policy, values, scores):
    # Replay the default five-minute causal issue rule, including censored
    # issues and the refractory clock across gaps, separately for each visit.
    flags = dict(head=np.zeros(len(scores), bool) if policy.disabled else scores >= policy.cutoff,
                 forecast=forecast_flags(values, 5)[direction],
                 forecast_with_confirmation=forecast_flags(
                     values, 5, allow_late_confirmation=True)[direction])
    out = {}
    for key, flag in flags.items():
        issue = np.zeros(len(scores), bool)
        issue[_issue(origins, np.flatnonzero(flag & available))] = True
        out[key] = (flag, flag & available, issue)
    return out


def audit_batches(primary, nine, *, plan, scaler_sha256, policies, budget):
    """Compare original mixed holdout with all nine, requiring all visits eligible.

    policies maps low and high to (path, independent SHA256) at the same budget.
    Counts cover every common origin, including rows missing future targets.
    Changes are exact inequalities. Flag changes precede risk and refractory
    filtering. Issue changes count differing origin positions, not events.
    """
    _typed(plan, Plan)
    _pin(scaler_sha256)
    _require(plan.architecture == "native" and plan.optimize_alarms
             and type(policies) is dict and set(policies) == {"low", "high"})
    left = _index(primary, HOLDOUT, 7, plan, scaler_sha256)
    right = _index(nine, {_NAME}, 9, plan, scaler_sha256)
    a, b = primary.points.binding, nine.points.binding
    _require(a == replace(b, outer_inputs=a.outer_inputs, outer_windows=a.outer_windows,
                          array_sha256=a.array_sha256) and left.keys() < right.keys())
    pairs = [(left[k], right[k]) for k in left]
    # Same visit order for the equality check only. Preserve original array
    # positions and batch boundaries in each run, including non-Dubosson rows.
    _require(all(np.array_equal(x.origins, y.origins) for (x, _), (y, _) in pairs))
    _require(input_digest(Windows([v[0] for v in left.values()], primary.rows.data.stats))
             == input_digest(Windows([right[k][0] for k in left], nine.rows.data.stats)))
    i = np.concatenate([x[1] for x, _ in pairs])
    j = np.concatenate([y[1] for _, y in pairs])
    x, y = primary.points.predictions[i], nine.points.predictions[j]
    size = a.batch_size
    m, n = len(primary.rows) % size, len(nine.rows) % size
    u, v = i >= len(primary.rows)-m, j >= len(nine.rows)-n
    batch = dict(size=size, primary_tail_size=m, nine_tail_size=n,
                 primary_tail_overlap=int(u.sum()), nine_tail_overlap=int(v.sum()),
                 both_tails=int((u & v).sum()), changed_tail_membership=int((u != v).sum()),
                 changed_position=int((i % size != j % size).sum()))
    points = {"all": _difference(x, y)}
    for h in (30, 60, 120):
        col = h // 5 - 1
        points[str(h)] = _difference(x[:, col], y[:, col])
    scores, decisions = {}, {}
    for direction, (path, pin) in policies.items():
        binding = PolicyBinding(a.package_sha256, a.best_sha256, a.validation_digest,
                                a.split, a.best_update, direction, budget)
        policy = load_policy(path, expected_sha256=pin, binding=binding)
        scores[direction] = _difference(primary.heads[direction][i], nine.heads[direction][j])
        totals = {}
        for (s, p), (_, q) in pairs:
            opportunity = _reference(s, direction, 5, False, False)[1]
            available = opportunity[s.times.searchsorted(s.origins)]
            first, second = (
                _choices(s.origins, available, direction, policy, run.points.predictions[ix],
                         run.heads[direction][ix])
                for run, ix in ((primary, p), (nine, q)))
            for key in first:
                counts = totals.setdefault(key, dict(flags=0, at_risk=0, issued=0))
                for field, f, g in zip(counts, first[key], second[key]):
                    counts[field] += int(np.count_nonzero(f != g))
        decisions[direction] = totals
    return dict(people=len(left), visits=len(left), origins=len(i), batch=batch,
                points_mgdl=points, scores=scores, decision_changes=decisions)
