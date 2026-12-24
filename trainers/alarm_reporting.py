"""Private paired reporting for one frozen alarm direction and policy per arm.

Supply two mappings or iterables of ((cohort, participant, visit), EventResult)
pairs. Visit keys must distinguish source years. Both scorers bind timestamps,
glucose, forecast availability and evaluation settings to a private digest.
Only public cohort labels may be used as cohort keys. No participant or visit keys are returned.
This generic A-minus-B reducer checks unchanged scorer output but cannot infer
predictor labels. For outer comparisons use alarm_support.outer_alarm_report.
"""
from collections import Counter, defaultdict
from collections.abc import Mapping
from numbers import Integral
from statistics import median

import numpy as np

from trainers.native_events import EventResult, MINUTE


_DAY = 1440 * MINUTE
_REFERENCE = ("cadence_minutes", "episodes", "eligible_onsets", "segments",
              "left_censored", "opportunities", "exposed_slots", "exposure_ns")
_COUNTS = ("segments", "left_censored", "confirmed_onsets", "eligible_onsets",
           "censored_onsets", "unrecovered", "opportunities", "exposed_slots",
           "censored_slots", "refractory_suppressed", "issued", "scored_alarms",
           "censored_alarms", "matched", "missed", "false_alarms")
_METRICS = ("participant_sensitivity", "pooled_precision", "false_per_day", "warnings_per_day",
            "pooled_sensitivity")


def _index(rows):
    indexed = {}
    for key, result in (rows.items() if isinstance(rows, Mapping) else rows):
        if (not isinstance(key, tuple) or len(key) != 3 or
                not all(isinstance(k, str) and k.strip() for k in key) or key in indexed
                or type(result) is not EventResult):
            raise ValueError("Expected unique recording keys and event results")
        result._check_scored()
        indexed[key] = result
    return indexed


def _divide(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def _ratios(totals):
    sensitivity_sum, positive, hits, alarms, days, events = totals.T
    return np.column_stack((_divide(sensitivity_sum, positive), _divide(hits, alarms),
                            _divide(alarms - hits, days), _divide(alarms, days),
                            _divide(hits, events)))


def _summary(people):
    total = Counter()
    leads, owners, rows = [], [], []
    for visits in people:
        person = Counter()
        for result in visits:
            report = result.summary()
            person.update({k: int(report[k]) for k in _COUNTS})
            person["exposure_ns"] += int(result.exposure_ns)
            leads.extend(result.lead_minutes)
            owners.extend([len(rows)] * len(result.lead_minutes))
        total.update(person)
        events, hits = person["eligible_onsets"], person["matched"]
        rows.append((hits/events if events else 0., int(events > 0), hits,
                     person["scored_alarms"], person["exposure_ns"] / _DAY, events))
    table = np.asarray(rows, dtype=float)
    metrics = {name: float(v) if np.isfinite(v) else None
               for name, v in zip(_METRICS, _ratios(table.sum(axis=0, keepdims=True))[0])}
    days = total.pop("exposure_ns") / _DAY
    report = dict(total, **metrics, people=len(people), visits=sum(map(len, people)),
                  people_with_events=int(table[:, 1].sum()), eligible_person_days=days,
                  median_lead_minutes=float(median(leads)) if leads else None)
    order = np.argsort(leads)
    return report, table, (np.asarray(leads)[order], np.asarray(owners, dtype=int)[order])


def _medians(leads, weights):
    """Weighted event medians under participant resampling, with both middle ranks."""
    values, owners = leads
    out = np.full(len(weights), np.nan)
    if not len(values):
        return out
    # Bound the temporary cumulative table even in high-event cohorts.
    step = max(1, 1_000_000 // len(values))
    for i in range(0, len(weights), step):
        counts = weights[i:i+step, owners].cumsum(axis=1)
        n = counts[:, -1]
        present = n > 0
        lo = np.argmax(counts > ((n-1)//2)[:, None], axis=1)
        hi = np.argmax(counts > (n//2)[:, None], axis=1)
        out[i:i+len(n)][present] = (values[lo[present]] + values[hi[present]]) / 2
    return out


def _interval(samples, support):
    defined = samples[np.isfinite(samples)]
    interval = None
    if support >= 2 and len(defined) >= 2:
        interval = np.quantile(defined, [.025, .975]).tolist()
    return dict(ci95=interval, defined_draws=len(defined),
                sparse=support < 10 or len(defined) < len(samples))


def _paired(a, b, leads_a, leads_b, draws, rng):
    # A row represents one whole participant, all visits pooled. Reuse one
    # set of multiplicities for both systems, absolute estimates and differences.
    n = len(a)
    point = _ratios(a.sum(axis=0, keepdims=True)) - _ratios(b.sum(axis=0, keepdims=True))
    estimates = np.empty((2, draws, len(_METRICS)+1))
    probabilities = np.full(n, 1/n)
    for start in range(0, draws, 256):
        block = estimates[:, start:start+256]
        weights = rng.multinomial(n, probabilities, size=block.shape[1])
        for k, (table, leads) in enumerate(((a, leads_a), (b, leads_b))):
            block[k, :, :-1] = _ratios(weights @ table)
            block[k, :, -1] = _medians(leads, weights)

    out = {}
    absolute = [{}, {}]
    for j, (key, col) in enumerate(zip((*_METRICS, "median_lead_minutes"), (1, 3, 4, 4, 5, 2))):
        support = [int(np.count_nonzero(x[:, col])) for x in (a, b)]
        for k in (0, 1):
            absolute[k][key] = dict(support=support[k],
                                    **_interval(estimates[k, :, j], support[k]))
        # Warnings may match different episodes. Describe each arm's lead
        # time among its own hits without claiming event-level paired times.
        if key != "median_lead_minutes":
            delta = estimates[0, :, j] - estimates[1, :, j]
            out[key] = dict(difference=float(point[0, j]) if np.isfinite(point[0, j]) else None,
                            support_a=support[0], support_b=support[1],
                            **_interval(delta, min(support)))
    return out, *absolute


def alarm_report(a, b, *, expected_cohorts, draws=10000, seed=42):
    """A minus B, pointwise percentile intervals conditional on defined draws.

    Include every participant in every resampling frame. Rate denominators use
    elapsed eligible person-days and only scored warnings enter either rate.
    Participant sensitivity averages event-positive participants after pooling
    visits. Pooled sensitivity is the fraction of all eligible events detected.
    Lead time is conditional on each system's matched episodes.
    Precision pools counts and requires two contributing people per arm for
    an interval, without restricting to people alerted by both. Sparse flags
    indicate fewer than ten contributors in either arm or any undefined draws.
    """
    if (isinstance(expected_cohorts, str) or
            any(isinstance(x, bool) or not isinstance(x, Integral) for x in (draws, seed))
            or draws < 2 or seed < 0):
        raise ValueError("Invalid bootstrap design")
    expected = set(expected_cohorts)
    left, right = _index(a), _index(b)
    if not expected or left.keys() != right.keys() or {k[0] for k in left} != expected:
        raise ValueError("Unmatched visits or missing cohorts")
    groups = defaultdict(dict)
    for key in sorted(left):
        x, y = left[key], right[key]
        if (not x.reference_digest or x.reference_digest != y.reference_digest
                or any(getattr(x, field) != getattr(y, field) for field in _REFERENCE)):
            raise ValueError("Mismatched event reference or exposure")
        pair = groups[key[0]].setdefault(key[1], ([], []))
        pair[0].append(x)
        pair[1].append(y)

    rng = np.random.default_rng(int(seed))
    cohorts = {}
    for name, group in groups.items():
        visits_a, visits_b = zip(*group.values())
        summary_a, table_a, leads_a = _summary(visits_a)
        summary_b, table_b, leads_b = _summary(visits_b)
        paired, left_ci, right_ci = _paired(table_a, table_b, leads_a, leads_b, int(draws), rng)
        cohorts[name] = dict(a=summary_a, b=summary_b, paired=paired,
                             intervals=dict(a=left_ci, b=right_ci))
    return dict(contrast="A - B", draws=int(draws), seed=int(seed), cohorts=cohorts)
