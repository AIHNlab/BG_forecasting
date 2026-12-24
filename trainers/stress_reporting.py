"""Descriptive paired RMSE after frozen outer inference. No selection or tests.

Supply the trusted, immutable StressResult directly from frozen_stress, the
same rows and the verified primary points from verified_forecasts. Keep the
independent primary point receipt. The receipt authenticates the original
forecasts, not the disturbance. No private keys or prediction arrays returned.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import math
import re

import numpy as np

from trainers.forecast_family import SETTINGS
from trainers.frozen_outer_points import _FrozenPoints
from trainers.native_pilot import PLAN
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_stress import PairedErrors, StressResult
from trainers.paired_rmse import HORIZONS, _report, _resample
from trainers.validation_perturbations import SCENARIOS
from trainers.verified_forecasts import ForecastPopulation, _recount


# Source capabilities in dataloaders/native_sources.py. Never select cohorts
# from observed event counts or from whether a prediction changed.
_ALL = frozenset(c for _, names in SETTINGS for c in names)
_MEAL = frozenset({"Ohio", "Tidepool_SAP100", "T1DEXI"})
_BOLUS = frozenset({"Ohio", "Tidepool_SAP100", "Tidepool_HCL150", "T1DEXI",
                     "Shanghai_T1DM", "Shanghai_T2DM"})
_CHANNEL = {"no_events": _BOLUS | _MEAL, "no_bolus": _BOLUS, "no_meals": _MEAL,
            "bolus_thin_25": _BOLUS, "bolus_thin_50": _BOLUS,
            "meal_delay_30": _MEAL, "meal_delay_60": _MEAL,
            "cgm_outage_30": _ALL, "cgm_outage_60": _ALL}
_DRAWS = 10_000


def _require(ok):
    if not ok:
        raise ValueError("Invalid frozen sensitivity inputs or paired support")


def _valid(x):
    return (type(x) is PairedErrors and type(x.count) is int and x.count >= 0
            and all(math.isfinite(v) and v >= 0 and (x.count or v == 0)
                    for v in (x.original_sse, x.disturbed_sse)))


def _check(result, rows, primary, role, scenario, pin):
    _require(type(result) is StressResult and type(rows) is _OuterRows
             and type(primary) is _FrozenPoints and type(pin) is str
             and re.fullmatch("[a-f0-9]{64}", pin) and result.prediction_sha256 == pin
             and role in ("test", "holdout") and role == rows.partition == result.partition
             and scenario in SCENARIOS and scenario in _CHANNEL and scenario == result.scenario
             and type(result.origins) is int and type(result.changed_origins) is int
             and 0 <= result.changed_origins <= result.origins == len(rows))
    b = primary.binding
    _require(b.partition == role and b.settings == rows.settings and b.outer_windows == len(rows)
             and b.outer_inputs == input_digest(rows.data)
             and b.plan in (replace(PLAN, mode="full"), replace(PLAN, mode="cgm")))
    primary.reverify(pin)
    visits = rows._check()
    people = Counter()
    for s in visits.values():
        people[s.cohort, s.record.person] += len(s.origins)
    keys = {(c, p, h) for c, p in people for h in HORIZONS}
    _require(result.all_rows.keys() == result.changed_rows.keys() == keys)
    originals, _ = _recount(ForecastPopulation(rows, {"primary": primary}))
    reference = {(r.cohort, r.participant, r.minutes): r for r in originals["primary"]}
    lower = upper = 0
    for (c, p), size in people.items():
        least, most = 0, size if c in _CHANNEL[scenario] else 0
        for h in HORIZONS:
            key = c, p, h
            a, d = result.all_rows[key], result.changed_rows[key]
            _require(_valid(a) and _valid(d) and d.count <= a.count <= size)
            r = reference.get(key)
            _require(a.count == (r.count if r else 0)
                     and math.isclose(a.original_sse, r.squared_error_sum if r else 0, rel_tol=1e-10))
            # Unchanged inputs reuse the exact original predictions. Compare
            # sums with tolerance for different floating-point accumulation.
            tol = 1e-10 * max(a.original_sse, a.disturbed_sse)
            _require(d.original_sse <= a.original_sse and d.disturbed_sse <= a.disturbed_sse
                     and abs((a.original_sse-d.original_sse) -
                             (a.disturbed_sse-d.disturbed_sse)) <= tol)
            if a.count == d.count:
                _require(a == d)
            least = max(least, d.count)
            most = min(most, size - (a.count - d.count))
        _require(least <= most)
        lower += least
        upper += most
    _require(lower <= result.changed_origins <= upper)
    return people


def _subset(table, groups, selected):
    # Restart the same stream for each subset. Every person in each stratum
    # retains their position even when they have no measured changed targets.
    rng = np.random.default_rng(42)
    estimates = {}
    required = sorted(set(groups) & selected)
    total = np.zeros((_DRAWS, 3))
    points, sizes = [], []
    for cohort in sorted(groups):
        people = sorted(groups[cohort])
        delta = np.full((len(people), 3), np.nan)
        counts = np.zeros(3, dtype=np.int64)
        for i, p in enumerate(people):
            for j, h in enumerate(HORIZONS):
                v = table[cohort, p, h]
                if v.count:
                    counts[j] += v.count
                    delta[i, j] = (math.sqrt(v.disturbed_sse / v.count)
                                   - math.sqrt(v.original_sse / v.count))
        support = np.isfinite(delta).sum(axis=0)
        point = np.divide(np.nansum(delta, axis=0), support, where=support > 0,
                          out=np.full(3, np.nan))
        samples = _resample(delta, rng, _DRAWS)
        estimates[cohort] = dict(people=support.tolist(), targets=counts.tolist(),
                                 **_report(point, samples, support, paired=True))
        if cohort in required:
            total += samples  # NaN propagates if any required cell is missing.
            points.append(point)
            sizes.append(support)
    if required:
        macro = _report(np.mean(points, axis=0), total / len(required),
                        np.min(sizes, axis=0), paired=True)
    else:
        macro = _report(np.full(3, np.nan), np.full_like(total, np.nan),
                        np.zeros(3, dtype=int), paired=True)
    # Counts are descriptive denominators, never weights for the macro mean.
    for j, h in enumerate(HORIZONS):
        for field in ("people", "targets"):
            macro[str(h)][field] = sum(estimates[c][field][j] for c in required)
    full = {field: [sum(row[field][j] for row in estimates.values()) for j in range(3)]
            for field in ("people", "targets")}
    return dict(cohorts=estimates, macro=macro, full_population=full)


def stress_report(result, *, rows, primary, partition, scenario, expected_prediction_sha256):
    """One scenario, one whole partition. Missing cells have difference=None.

    Cohort outputs cover the whole population. Macro contrasts use the fixed
    channel-supporting cohorts, including any with no measured changes. A
    changed-origin count is available only for the entire partition.
    """
    people = _check(result, rows, primary, partition, scenario, expected_prediction_sha256)
    settings = {}
    for name, cohorts in SETTINGS:
        if (name == "holdout") != (partition == "holdout"):
            continue
        groups = defaultdict(dict)
        for (c, p), n in people.items():
            if c in cohorts:
                groups[c][p] = n
        _require(set(groups) == set(cohorts))
        selected = _CHANNEL[scenario].intersection(cohorts)
        population = {c: dict(people=len(group), origins=sum(group.values()))
                      for c, group in sorted(groups.items())}
        settings[name] = dict(population=population, required_cohorts=sorted(selected),
                              all_eligible=_subset(result.all_rows, groups, selected),
                              changed_only=_subset(result.changed_rows, groups, selected))
    return dict(partition=partition, scenario=scenario, units="mg/dL",
                contrast="perturbed RMSE minus original RMSE", horizons_minutes=list(HORIZONS),
                origins=result.origins, changed_origins=result.changed_origins,
                changed_definition="Scaled input differs before model-specific masking",
                seed=42, draws=_DRAWS, interval="pointwise percentile 95% conditional on defined draws",
                settings=settings)
