"""CPU threshold selection for one direction on fixed development validation visits.

The caller supplies approved cohort labels, a fixed grid, one causal score vector
per visit, and a pooled false-alert budget. No participant keys leave this helper.
An off decision means issue no alerts, including at probability one.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Real

import numpy as np

from data.partitions import HOLDOUT
from trainers.native_events import MINUTE, evaluate_events


@dataclass(frozen=True)
class Visit:
    partition: str
    cohort: str
    person: str
    visit: str  # unique recording key within cohort/person, including source year
    times_ns: np.ndarray
    glucose: np.ndarray
    scores: np.ndarray
    cadence_minutes: int
    scenario: str | None = None


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Require a finite number")
    return float(value)


_DAY_NS = 1440 * MINUTE


def _sensitivity(rates):
    # Preserve readable numbers, with reduced integer ratios for exact replay.
    if not rates:
        return dict(sensitivity=None, sensitivity_ratio=None)
    mean = sum(rates, Fraction()) / len(rates)
    return dict(sensitivity=float(mean), sensitivity_ratio=[mean.numerator, mean.denominator])


def _summary(counts):
    # Pool visit counts within each person before taking sensitivity ratios.
    events, hits, false, exposure = map(sum, zip(*counts))
    sensitivities = [Fraction(h, e) for e, h, _, _ in counts if e]
    return dict(people=len(counts), people_with_events=len(sensitivities),
                eligible_events=events, matched=hits, false_alerts=false,
                exposure_ns=exposure, eligible_person_days=exposure / _DAY_NS,
                false_per_day=false * _DAY_NS / exposure if exposure else None,
                **_sensitivity(sensitivities))


def _feasible(row, budget):
    # Compare to the exact value of the supplied numeric budget before rounding.
    numerator, denominator = budget.as_integer_ratio()
    return row["exposure_ns"] > 0 and (
        row["false_alerts"] * _DAY_NS * denominator <= row["exposure_ns"] * numerator)


def _rank(row):
    return Fraction(*row["sensitivity_ratio"]), -row["false_alerts"], row["threshold"]


def _aggregate(people, threshold, budget):
    groups = defaultdict(list)
    for (cohort, _), counts in people.items():
        groups[cohort].append(counts)
    cohorts = {c: _summary(groups[c]) for c in sorted(groups)}
    rates = [Fraction(*r["sensitivity_ratio"]) for r in cohorts.values() if r["eligible_events"]]
    total = {k: sum(c[k] for c in cohorts.values()) for k in
             ("people", "people_with_events", "eligible_events", "matched", "false_alerts", "exposure_ns")}
    ns = total["exposure_ns"]
    # Event-free cohorts still contribute elapsed exposure and false alerts.
    return dict(threshold=threshold, cohorts=cohorts, feasible=_feasible(total, budget),
                eligible_person_days=ns / _DAY_NS,
                false_per_day=total["false_alerts"] * _DAY_NS / ns if ns else None,
                **_sensitivity(rates), **total)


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
        reference = None
        # Fix availability before thresholding. Never drop subthreshold scores.
        p = np.array(row.scores, dtype=float, copy=True)
        for cut in grid:
            result = evaluate_events(row.times_ns, row.glucose, p, direction=direction,
                                     threshold=cut, cadence_minutes=row.cadence_minutes,
                                     sensitivity=sensitivity, strict=strict)
            eligibility = (result.eligible_onsets, result.opportunities,
                           result.exposed_slots, result.exposure_ns)
            if reference is not None and eligibility != reference:
                raise ValueError("Eligibility changed across thresholds")
            reference = eligibility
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
