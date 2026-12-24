"""CPU multi-cutoff companion to native_events and validation_threshold.

Scan segment state once per visit. Each cutoff still needs a score comparison,
a chronological refractory pass and one-to-one matching. Stream results so
memory scales with one visit, not the number of visits times the grid size.
"""
from collections import defaultdict

import numpy as np

from data.partitions import HOLDOUT
from trainers.native_events import EventResult, MINUTE, _reference_digest, _segments
from trainers.validation_threshold import _aggregate, _number, _rank


def _issue(t, candidates):
    # Include censored alarms and never reset at gaps. Chunk the conversion to
    # Python integers to bound transient storage and avoid int64 time overflow.
    accepted = []
    ready = None
    for base in range(0, len(candidates), 65536):
        times = t[candidates[base:base + 65536]].tolist()
        for j, time in enumerate(times):
            if ready is None or time >= ready:
                accepted.append(base + j)
                ready = time + 30 * MINUTE
    return candidates[accepted]


def evaluate_sweep(times_ns, glucose, scores, *, direction, thresholds,
                   cadence_minutes=5, sensitivity=False, strict=False):
    """Yield (cutoff, EventResult) for sorted unique cutoffs on one recording.

    Pass the same issue-time risk mask as evaluate_events. For advance
    warnings set scores to NaN at current glucose <70 (low) or >180 (high).
    """
    grid = sorted(set(map(_number, thresholds)))
    t = np.asarray(times_ns)
    y, p = np.asarray(glucose, dtype=float), np.array(scores, dtype=float, copy=True)
    if (t.ndim != 1 or t.shape != y.shape or t.shape != p.shape or
            (t.size and t.dtype.kind != "i") or np.any(t[1:] <= t[:-1])):
        raise ValueError("Expected aligned vectors and increasing signed integer nanoseconds")
    t = t.astype(np.int64, copy=False)
    if (direction not in ("low", "high") or cadence_minutes not in (5, 15)
            or not isinstance(sensitivity, bool) or not isinstance(strict, bool)
            or not grid or grid[0] < 0 or grid[-1] > 1 or np.any((p < 0) | (p > 1))):
        raise ValueError("Invalid event sweep policy or probabilities")
    cadence_minutes = int(cadence_minutes)
    n = 2 if cadence_minutes == 15 else (4 if sensitivity else 3)
    tolerance = 0 if strict else 2 * MINUTE
    abnormal = y < 70 if direction == "low" else y > 180
    available = np.isfinite(p)
    measured = np.isfinite(y) & (y > 0)
    reference = _reference_digest(t, y, measured, available, direction, cadence_minutes,
                                  sensitivity, strict)
    opportunity = np.zeros(len(t), dtype=bool)
    exposed = np.zeros(len(t), dtype=bool)
    episodes, eligible, lower = [], [], []
    segments = left = exposure_ns = 0
    for first, stop in _segments(t, measured, cadence_minutes * MINUTE, tolerance):
        segments += 1
        active = bool(abnormal[first])
        left += int(active)
        streak = 0
        onset = None
        lo = first
        cutoff = int(t[stop - n]) - 60 * MINUTE if stop - first >= n else None
        for i in range(first, stop):
            streak = streak + 1 if abnormal[i] != active else 0
            if streak == n:
                active = not active
                streak = 0
                start = i - n + 1
                if active:
                    onset = start
                    # The preceding risk set is complete by confirmation.
                    # Clamp the closed left bound to this segment's first row.
                    while int(t[start]) - int(t[lo]) > 60 * MINUTE:
                        lo += 1
                    if exposed[lo:start].any():
                        eligible.append(start)
                        lower.append(lo)
                elif onset is not None:
                    episodes.append((onset, start))
                    onset = None
            if active or not available[i]:
                continue
            opportunity[i] = True
            if cutoff is not None and int(t[i]) <= cutoff:
                exposed[i] = True
                exposure_ns += int(t[i + 1]) - int(t[i])
        if onset is not None:
            episodes.append((onset, None))

    episodes, eligible = tuple(episodes), tuple(eligible)
    opportunities = int(opportunity.sum())
    slots = int(exposed.sum())
    p[~opportunity] = np.nan
    for cut in grid:
        candidates = np.flatnonzero(p >= cut)
        issued = _issue(t, candidates)
        scored = issued[exposed[issued]]
        # First scored alarm in each eligible interval, skipping consumed alarms.
        # start is excluded, so an alarm at onset remains available for later events.
        cursor = 0
        matches, leads = [], []
        for start, index in zip(eligible, scored.searchsorted(lower).tolist()):
            cursor = max(cursor, index)
            if cursor < len(scored) and scored[cursor] < start:
                alarm = int(scored[cursor])
                matches.append((alarm, start))
                leads.append((int(t[start]) - int(t[alarm])) / MINUTE)
                cursor += 1
        yield cut, EventResult._scored(
            episodes, tuple(issued.tolist()), tuple(scored.tolist()), eligible,
            tuple(matches), tuple(leads), segments, left, opportunities,
            len(candidates) - len(issued), slots, cadence_minutes, exposure_ns,
            reference_digest=reference)


def select_threshold(visits, *, direction, thresholds, false_alerts_per_day,
                     expected_cohorts, allow_disable=True, sensitivity=False, strict=False):
    """Maximize macro sensitivity, then minimize false alerts, then prefer higher cutoffs.

    The budget constrains the pooled rate, not each cohort. Evaluate all cutoffs
    because refractory effects need not be monotone. Disable on zero eligible
    events, no exposure, no feasible cutoff or no feasible detection. Set
    allow_disable=False to raise instead. No test or holdout scoring API.
    """
    budget = _number(false_alerts_per_day)
    grid = sorted(set(map(_number, thresholds)))
    if (budget < 0 or not grid or grid[0] < 0 or grid[-1] > 1
            or direction not in ("low", "high") or type(allow_disable) is not bool
            or isinstance(expected_cohorts, str)):
        raise ValueError("Invalid selection policy")
    expected = set(expected_cohorts)
    rows = tuple(visits)
    if (not expected or expected & HOLDOUT or {r.cohort for r in rows} != expected
            or any(r.partition != "validation" or r.scenario is not None for r in rows)):
        raise ValueError("Require exactly the expected development validation cohorts")
    keys = [(r.cohort, r.person, r.visit) for r in rows]
    if any(not isinstance(k, str) or not k for key in keys for k in key) or len(set(keys)) != len(keys):
        raise ValueError("Require distinct, nonempty recording keys")

    counts = {cut: defaultdict(lambda: [0, 0, 0, 0]) for cut in grid}
    for row in rows:
        for cut, result in evaluate_sweep(row.times_ns, row.glucose, row.scores,
                                          direction=direction, thresholds=grid,
                                          cadence_minutes=row.cadence_minutes,
                                          sensitivity=sensitivity, strict=strict):
            n = counts[cut][row.cohort, row.person]
            n[0] += len(result.eligible_onsets)
            n[1] += len(result.matches)
            n[2] += len(result.scored) - len(result.matches)
            n[3] += result.exposure_ns

    candidates = [_aggregate(counts[t], t, budget) for t in grid]
    feasible = [r for r in candidates if r["feasible"]]
    if not candidates[0]["eligible_person_days"]:
        reason = "no_exposure"
    elif not candidates[0]["eligible_events"]:
        reason = "no_events"
    elif not feasible:
        reason = "no_feasible_cutoff"
    elif not any(r["matched"] for r in feasible):
        reason = "no_detections"
    else:
        reason = None
    if reason:
        if not allow_disable:
            raise ValueError(reason)
        off = {key: (e, 0, 0, ns) for key, (e, _, _, ns) in counts[grid[0]].items()}
        selected = _aggregate(off, None, budget)
    else:
        selected = max(feasible, key=_rank)
    return dict(direction=direction, false_alerts_per_day=budget, disabled=reason is not None,
                reason=reason, selected=selected, candidates=candidates)
