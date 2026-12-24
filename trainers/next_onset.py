"""Descriptive next-onset sensitivity on immutable, approved outer visits.

Pass the unmodified score_outer_alarms return and the same arguments as
verify_outer_alarms to next_onset_report. For score-free planning, call
next_onset_support with the same stratum and independently pinned input_digest
instead of scores and policy pins. Neither path fits a cutoff or issues alarms.
Lead times are elapsed minutes pooled over matched hits, never averaged
over visits or people. Only aggregate counts, rates and medians are returned.
Near-gap counts concern a segment following a break with fewer than n
direction-normal readings before its first confirmed onset. The visit start
is excluded. Such events are counted separately even if not eligible.
Run the generated example suite from the project root with
python -B -m unittest discover -s tests -p test_next_onset.py
"""
from collections import Counter, defaultdict
import math
from statistics import median

import numpy as np

from trainers.alarm_support import _ARMS, _GROUPS, _key, _reference, verify_outer_alarms
from trainers.native_events import MINUTE
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.validation_predictions import _group


def _require(ok):
    if not ok:
        raise ValueError("Invalid next-onset support or policy")


def _windows(s, direction, cadence, strict, sensitivity):
    fields, _, exposed, segment = _reference(
        s, direction, cadence, strict, sensitivity, with_segments=True)
    n = 2 if cadence == 15 else (4 if sensitivity else 3)
    eligible = set(fields["eligible_onsets"])
    windows = {}
    near = near_locked = near_next = 0
    previous = recovery = None
    for onset, end in fields["episodes"]:
        first = int(segment[onset])
        if previous is not None and previous < first:
            previous = recovery = None
        # _reference gives the first reading of a confirmed recovery.
        floor = first if previous is None else recovery + n - 1
        lo = max(floor, int(s.times.searchsorted(int(s.times[onset]) - 60 * MINUTE)))
        if exposed[lo:onset].any():
            windows[onset] = lo
        # Exclude the visit's first segment. Count direction-normal readings
        # since the break, not just the immediately preceding normal streak.
        if first and previous is None:
            y = s.values[first:onset]
            if np.count_nonzero(y >= 70 if direction == "low" else y <= 180) < n:
                near += 1
                near_locked += int(onset in eligible)
                near_next += int(onset in windows)
        previous, recovery = onset, end
    _require(windows.keys() <= eligible)
    counts = Counter(visits=1, segments=fields["segments"], left_censored=fields["left_censored"],
                     confirmed_onsets=len(fields["episodes"]), opportunities=fields["opportunities"],
                     exposed_slots=fields["exposed_slots"], exposure_ns=fields["exposure_ns"],
                     locked_eligible=len(eligible), next_eligible=len(windows),
                     eligibility_lost=len(eligible) - len(windows), near_gap_onsets=near,
                     near_gap_locked_eligible=near_locked, near_gap_next_eligible=near_next)
    return counts, windows


def _warnings(result, windows, times, leads):
    # Keep integer elapsed nanoseconds until after pooling, including jitter.
    leads["locked"].extend(int(times[onset]) - int(times[issue])
                           for issue, onset in result.matches)
    # Windows are disjoint. Consume only scored issues. In particular an
    # unmatched repeat cannot carry forward to the next recovery interval.
    scored = result.scored
    cursor = repeats = 0
    hits = set()
    for onset, lo in windows.items():
        while cursor < len(scored) and scored[cursor] < lo:
            cursor += 1
        if cursor < len(scored) and scored[cursor] < onset:
            hits.add(onset)
            leads["next"].append(int(times[onset]) - int(times[scored[cursor]]))
            cursor += 1
            while cursor < len(scored) and scored[cursor] < onset:
                repeats += 1
                cursor += 1
    locked = {onset for _, onset in result.matches}
    onsets = [onset for onset, _ in result.episodes]
    prior = dict(zip(onsets[1:], onsets))
    # A verified match is within one segment, so any intermediate onset
    # necessarily belongs to that segment too.
    spanning = sum(issue < prior.get(onset, issue) for issue, onset in result.matches)
    return Counter(issued=len(result.issued), refractory_suppressed=result.suppressed,
                   scored_alarms=len(scored), censored_alarms=len(result.issued)-len(scored),
                   locked_hits=len(locked), next_hits=len(hits), unmatched_repeats=repeats,
                   locked_spanning_onset=spanning, hits_lost_ineligible=len(locked - windows.keys()),
                   hits_lost_still_eligible=len((locked & windows.keys()) - hits),
                   hits_gained=len(hits - locked))


def _summary(people, lead_groups):
    scored = lead_groups is not None
    total = Counter()
    for person in people:
        total.update(person)
    days = total["exposure_ns"] / (1440 * MINUTE)
    out = dict(total, people=len(people), eligible_person_days=days)
    alarms = total["scored_alarms"]
    if scored:
        out["warnings_per_day"] = alarms / days if days else None
    for rule in ("locked", "next"):
        events, hits = rule + "_eligible", rule + "_hits"
        supported = [p for p in people if p[events]]
        out[rule + "_people_with_events"] = len(supported)
        if scored:
            h, e = total[hits], total[events]
            elapsed = [ns for group in lead_groups for ns in group[rule]]
            _require(len(elapsed) == h)
            out[rule + "_median_lead_minutes"] = median(elapsed) / MINUTE if h else None
            out[rule + "_participant_sensitivity"] = (
                math.fsum(p[hits] / p[events] for p in supported) / len(supported) if supported else None)
            out[rule + "_pooled_sensitivity"] = h / e if e else None
            out[rule + "_pooled_precision"] = h / alarms if alarms else None
            out[rule + "_false_alarms"] = alarms - h
            out[rule + "_false_per_day"] = (alarms - h) / days if days else None
    return out


def _aggregate(rows, results, *, partition, groups, cadence, direction, expected_cohorts,
               strict, sensitivity):
    arms = _ARMS if results is not None else ("support",)
    people = {arm: defaultdict(Counter) for arm in arms}
    leads = {arm: defaultdict(lambda: {"locked": [], "next": []}) for arm in arms}
    for s in rows.data.series:
        if s.record.cadence != cadence or _group(s) not in groups:
            continue
        counts, windows = _windows(s, direction, cadence, strict, sensitivity)
        key = _key(s)
        for arm in arms:
            person = people[arm][key[:2]]
            person.update(counts)
            if results is not None:
                person.update(_warnings(results[arm][key], windows, s.times, leads[arm][key[0]]))
    summaries = {}
    for arm, records in people.items():
        cohorts = defaultdict(list)
        for (cohort, _), person in records.items():
            cohorts[cohort].append(person)
        _require(cohorts and set(cohorts) == set(expected_cohorts))
        summaries[arm] = dict(
            pooled=_summary(records.values(), leads[arm].values() if results is not None else None),
            cohorts={c: _summary(v, [leads[arm][c]] if results is not None else None)
                     for c, v in cohorts.items()})
    return dict(partition=partition, direction=direction, cadence_minutes=cadence,
                strict=strict, sensitivity=sensitivity, groups=sorted(set(groups)), **summaries)


def next_onset_report(rows, results, *, partition, groups, cadence, direction, expected_cohorts,
                      expected_prediction_sha256, expected_policy_sha256, strict=False, sensitivity=False):
    """Compare locked and next-only attribution for each policy, pooling visits per person."""
    _require(isinstance(expected_cohorts, (set, frozenset, tuple, list)))
    args = dict(partition=partition, groups=groups, cadence=cadence, direction=direction,
                expected_cohorts=expected_cohorts, strict=strict, sensitivity=sensitivity)
    verify_outer_alarms(rows, results, expected_prediction_sha256=expected_prediction_sha256,
                        expected_policy_sha256=expected_policy_sha256, **args)
    return _aggregate(rows, results, **args)


def next_onset_support(rows, *, partition, groups, cadence, direction, expected_cohorts,
                       expected_inputs, strict=False, sensitivity=False):
    """Count eligibility changes and near-gap onsets without any prediction or policy."""
    _require(type(rows) is _OuterRows and partition == rows.partition
             and type(cadence) is int and cadence in (5, 15) and direction in ("low", "high")
             and type(strict) is bool and type(sensitivity) is bool
             and isinstance(groups, (set, frozenset, tuple, list)) and groups and set(groups) <= _GROUPS
             and isinstance(expected_cohorts, (set, frozenset, tuple, list)))
    rows._check()
    _require(type(expected_inputs) is str and input_digest(rows.data) == expected_inputs)
    return _aggregate(rows, None, partition=partition, groups=groups, cadence=cadence,
                      direction=direction, expected_cohorts=expected_cohorts,
                      strict=strict, sensitivity=sensitivity)
