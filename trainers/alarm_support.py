"""Independent alarm support checks. No model replay, cutoff search or score assembly.

Use the original, immutable verified data. Keep the original return of
score_outer_alarms and supply the same independently approved prediction and
policy pins. The in-memory integrity check assumes trusted scoring code.
"""
import json

import numpy as np

from data.windows import Settings
from trainers.alarm_reporting import alarm_report
from trainers.native_events import EventResult, MINUTE, _reference_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_alarms import _event_digest, _score_context
from trainers.validation_predictions import ValidationOutput, _group
from trainers.validation_threshold import Visit
from trainers.verified_validation import reverify_validation


_ARMS = ("head", "forecast", "forecast_with_confirmation")
_GROUPS = {"type1", "type2_insulin", "type2_noninsulin", "type2_unknown",
           "no_known_diabetes", "unknown_diagnosis_type"}


def _require(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent alarm support")


def _key(s):
    visit = json.dumps([s.record.dataset, s.record.visit], separators=(",", ":"))
    return s.cohort, s.record.person, visit


def _available(s, direction):
    # Forecast eligibility precedes the warning rule. Do not require a future
    # label or remove incomplete follow-up here: it can still affect issuance.
    ix = s.times.searchsorted(s.origins)
    _require(len(ix) and (ix < len(s.times)).all() and np.array_equal(s.times[ix], s.origins))
    mask = np.zeros(len(s.times), dtype=bool)
    mask[ix] = True
    mask &= s.values >= 70 if direction == "low" else s.values <= 180
    return mask


def verify_validation_alarms(data, output, *, validation_digest, include_confirmation=False):
    """Check every visit in both directions against the original validation pin."""
    reverify_validation(data, validation_digest)
    _require(data.cfg == Settings() and type(output) is ValidationOutput and output.scenario is None
             and type(include_confirmation) is bool and type(output.visits) is dict)
    arms = _ARMS if include_confirmation else _ARMS[:2]
    expected = {(a, d) for a in arms for d in ("low", "high")}
    _require(output.visits.keys() == expected and
             all(type(v) is list and len(v) == len(data.series) for v in output.visits.values()))
    seen = set()
    for i, s in enumerate(data.series):
        key, group = _key(s), _group(s)
        _require(key not in seen and np.array_equal(s.origins, s._origins()))
        seen.add(key)
        for direction in ("low", "high"):
            mask = _available(s, direction)
            for arm in arms:
                entry = output.visits[arm, direction][i]
                _require(type(entry) is tuple and len(entry) == 2 and entry[0] == group)
                v = entry[1]
                _require(type(v) is Visit and v.partition == "validation" and v.scenario is None
                         and (v.cohort, v.person, v.visit) == key and v.cadence_minutes == s.record.cadence
                         and np.array_equal(v.times_ns, s.times) and np.array_equal(v.glucose, s.values))
                p = v.scores
                _require(type(p) is np.ndarray and p.dtype == np.float64 and p.shape == mask.shape
                         and np.array_equal(np.isnan(p), ~mask))
                valid = p[mask]
                _require(((valid >= 0) & (valid <= 1)).all())
                if arm != "head":
                    _require(((valid == 0) | (valid == 1)).all())


def _reference(s, direction, cadence, strict, sensitivity, *, with_segments=False):
    """Vectorized run boundaries and at-risk support, shared by all predictors."""
    t, y = s.times, s.values
    available = _available(s, direction)
    abnormal = y < 70 if direction == "low" else y > 180
    digest = _reference_digest(t, y, np.isfinite(y) & (y > 0), available,
                               direction, cadence, sensitivity, strict)
    n = 2 if cadence == 15 else (4 if sensitivity else 3)
    i = np.arange(len(t))
    first = np.r_[True, np.abs(np.diff(t) - cadence * MINUTE) > (0 if strict else 2 * MINUTE)]
    # Segment starts set state immediately. Otherwise the most recent
    # confirmed run determines activity, including through pending recovery.
    change = first.copy()
    change[1:] |= abnormal[1:] != abnormal[:-1]
    run_start = np.maximum.accumulate(np.where(change, i, 0))
    confirmed = first | (i - run_start == n - 1)
    active = abnormal[np.maximum.accumulate(np.where(confirmed, i, 0))]
    opportunity = available & ~active
    last = np.r_[first[1:], True]
    end = np.minimum.accumulate(np.where(last, i, len(t))[::-1])[::-1]
    limit = end - (n - 1)
    exposed = opportunity & (limit >= i) & (t[limit.clip(min=0)] - t >= 60 * MINUTE)
    duration = int(np.diff(t)[exposed[:-1]].sum())

    # For each confirmed onset, look back to the last exposed origin strictly
    # before the first abnormal sample. Never cross a segment boundary.
    transitions = first.copy()
    transitions[1:] |= active[1:] != active[:-1]
    edges = np.flatnonzero(transitions)
    onset_edges = np.flatnonzero(active[edges] & ~first[edges])
    previous = np.maximum.accumulate(np.where(exposed, i, -1))
    segments = np.maximum.accumulate(np.where(first, i, 0))
    episodes, eligible = [], []
    for j in onset_edges:
        onset = int(edges[j]) - n + 1
        recovery = None
        if j + 1 < len(edges) and not first[edges[j+1]]:
            recovery = int(edges[j+1]) - n + 1
        episodes.append((onset, recovery))
        prior = previous[onset-1]
        if prior >= segments[onset] and t[onset] - t[prior] <= 60 * MINUTE:
            eligible.append(onset)
    fields = dict(reference_digest=digest, cadence_minutes=cadence, episodes=tuple(episodes),
                  eligible_onsets=tuple(eligible), segments=int(first.sum()),
                  left_censored=int(abnormal[first].sum()), opportunities=int(opportunity.sum()),
                  exposed_slots=int(exposed.sum()), exposure_ns=duration)
    if with_segments:
        return fields, opportunity, exposed, segments
    return fields, opportunity, exposed


def _check_issues(r, times, opportunity, exposed, segments):
    """Independently replay earliest eligible one-to-one matching in wall time."""
    _require(all(type(i) is int and 0 <= i < len(times) and opportunity[i] for i in r.issued))
    _require(all(int(times[j]) - int(times[i]) >= 30 * MINUTE
                 for i, j in zip(r.issued, r.issued[1:])))
    _require(type(r.suppressed) is int and 0 <= r.suppressed <= r.opportunities - len(r.issued)
             and r.scored == tuple(i for i in r.issued if exposed[i]))
    alarms = iter(r.scored)
    issue = next(alarms, None)
    matches, leads = [], []
    for onset in r.eligible_onsets:
        edge = int(times[onset]) - 60 * MINUTE
        while issue is not None and (issue < segments[onset] or times[issue] < edge):
            issue = next(alarms, None)
        if issue is not None and issue < onset:
            matches.append((issue, onset))
            leads.append((int(times[onset]) - int(times[issue])) / MINUTE)
            issue = next(alarms, None)
    _require(r.matches == tuple(matches) and r.lead_minutes == tuple(leads))


def verify_outer_alarms(rows, results, *, partition, groups, cadence, direction, expected_cohorts,
                        expected_prediction_sha256, expected_policy_sha256, strict=False, sensitivity=False):
    """Validate the complete three-arm score_outer_alarms return before reporting."""
    _require(type(rows) is _OuterRows and partition == rows.partition
             and type(cadence) is int and cadence in (5, 15) and direction in ("low", "high")
             and type(strict) is bool and type(sensitivity) is bool
             and isinstance(groups, (set, frozenset, list, tuple)) and groups and set(groups) <= _GROUPS
             and not isinstance(expected_cohorts, str))
    rows._check()
    context = _score_context(rows, groups, expected_prediction_sha256, expected_policy_sha256)
    selected = [s for s in rows.data.series if s.record.cadence == cadence and _group(s) in groups]
    keys = {_key(s) for s in selected}
    _require(keys and len(keys) == len(selected) and {k[0] for k in keys} == set(expected_cohorts))
    _require(type(results) is dict and results.keys() == set(_ARMS)
             and all(type(a) is dict and a.keys() == keys for a in results.values()))
    for s in selected:
        fields, opportunity, exposed, segments = _reference(
            s, direction, cadence, strict, sensitivity, with_segments=True)
        key = _key(s)
        events = [results[arm][key] for arm in _ARMS]
        _require(len({id(r) for r in events}) == len(events))
        for source, r in zip(_ARMS, events):
            _require(type(r) is EventResult and r._outer_digest == _event_digest(r, key, source, context))
            _require(all(getattr(r, k) == v for k, v in fields.items()))
            _check_issues(r, s.times, opportunity, exposed, segments)


def outer_alarm_report(rows, results, *, comparator, partition, groups, cadence, direction,
                       expected_cohorts, expected_prediction_sha256, expected_policy_sha256,
                       strict=False, sensitivity=False, draws=10000, seed=42):
    """Checked head-minus-forecast comparison. Return only the aggregate report."""
    _require(comparator in _ARMS[1:] and not isinstance(expected_cohorts, str))
    cohorts = set(expected_cohorts)
    verify_outer_alarms(rows, results, partition=partition, groups=groups, cadence=cadence,
                        direction=direction, expected_cohorts=cohorts, strict=strict,
                        sensitivity=sensitivity, expected_prediction_sha256=expected_prediction_sha256,
                        expected_policy_sha256=expected_policy_sha256)
    return alarm_report(results["head"], results[comparator],
                        expected_cohorts=cohorts, draws=draws, seed=seed)
