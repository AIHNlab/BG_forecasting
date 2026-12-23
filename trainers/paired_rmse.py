"""CPU-only absolute and paired summaries of fixed predictions, in the original RMSE units.

One row per supported cohort/participant/horizon after pooling visits. Omit an
unsupported person-horizon from BOTH models. Supply a nonempty fingerprint of
the same canonical measured origins (including visit, time and multiplicity)
for each pair. The caller must construct trustworthy fingerprints upstream.
No identifiers or bootstrap draws are returned except aggregate cohort labels.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


HORIZONS = (30, 60, 120)


@dataclass(frozen=True, repr=False)
class ParticipantStats:
    cohort: str
    participant: str
    minutes: int
    squared_error_sum: float
    count: int
    origin_fingerprint: str


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def holm(p_values):
    """Holm adjusted p-values in original order for one supplied family."""
    values = list(p_values)
    if any(not _finite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Expected finite probabilities")
    adjusted = [0.] * len(values)
    previous = 0.
    for rank, ix in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1., (len(values) - rank) * float(values[ix])))
        adjusted[ix] = previous
    return adjusted


def _index(rows):
    result = {}
    for row in rows:
        if (not isinstance(row, ParticipantStats)
                or not all(isinstance(x, str) and x.strip() for x in
                           (row.cohort, row.participant, row.origin_fingerprint))
                or not _integer(row.minutes) or row.minutes not in HORIZONS
                or not _integer(row.count) or row.count <= 0
                or not _finite(row.squared_error_sum) or row.squared_error_sum < 0):
            raise ValueError("Invalid or unsupported participant statistic")
        key = (row.cohort, row.participant, row.minutes)
        if key in result:
            raise ValueError("Pool visits before comparison")
        result[key] = (int(row.count), row.origin_fingerprint,
                       math.sqrt(float(row.squared_error_sum) / int(row.count)))
    return result


def _resample(values, rng, draws):
    # One participant draw per cluster across all horizons and both models.
    # Multiplicities from a multinomial avoid materializing repeated rows.
    n = len(values)
    valid = np.isfinite(values).astype(float)
    values = np.nan_to_num(values)
    out = np.full((draws, 3), np.nan)
    for start in range(0, draws, 256):
        block = out[start:start + 256]
        weights = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
        denom = weights @ valid
        np.divide(weights @ values, denom, out=block, where=denom > 0)
    return out


def _summary(point, samples, minimum, paired):
    kept = samples[np.isfinite(samples)]
    # A single participant cannot estimate between-participant uncertainty.
    # Ten is a caution flag only, not a guarantee of interval coverage.
    interval = None
    if minimum >= 2 and len(kept) >= 2:
        interval = np.quantile(kept, [.025, .975]).tolist()
    key = "difference" if paired else "rmse"
    return {key: float(point) if minimum else None, "ci95": interval, "valid_draws": len(kept),
            "min_people": int(minimum), "small_sample": bool(minimum < 10)}


def _report(point, samples, support, paired):
    result = {str(h): _summary(point[i], samples[:, i], support[i], paired)
              for i, h in enumerate(HORIZONS)}
    result["mean"] = _summary(point.mean(), samples.mean(axis=1), min(support), paired)
    return result


def compare(a, b, *, expected_cohorts, draws=10000, seed=42):
    """A minus B. Negative favors A. Percentile intervals are pointwise.

    Sample participants with replacement independently by cohort, preserving
    cohort size and cross-horizon pairing. A draw with zero observed people
    in a required cell is undefined for that estimate. Intervals condition
    on defined draws and report their number. Never reweight remaining cohorts.
    Suppress intervals involving a singleton cell. No p-values are inferred.
    """
    return _estimate(a, b, expected_cohorts, draws, seed, paired=True)


def absolute(rows, *, expected_cohorts, draws=10000, seed=42):
    """Pointwise participant bootstrap for one fixed model, in RMSE units.

    Supply one ParticipantStats per supported participant-horizon, pooling
    squared errors and counts across visits before taking the square root.
    For draw alignment with compare, use the same participant support, cohort
    set, seed and draw count. Each draw weights supported participants equally
    within cohorts, then cohorts equally, then the three horizons equally.

    Missing whole cohorts fail. A missing cohort-horizon gives rmse=None for
    that cell and all estimates requiring it. As for compare, singleton cells
    suppress intervals and valid_draws counts complete replicates per estimate.
    No uncertainty from retraining, model selection or cohort sampling is added.
    """
    return _estimate(rows, None, expected_cohorts, draws, seed, paired=False)


def _estimate(a, b, expected_cohorts, draws, seed, *, paired):
    if (not _integer(draws) or draws < 2 or not _integer(seed) or seed < 0
            or isinstance(expected_cohorts, str)):
        raise ValueError("Invalid comparison design")
    expected = set(expected_cohorts)
    left = _index(a)
    right = _index(b) if paired else None
    if (not expected or {key[0] for key in left} != expected
            or (paired and left.keys() != right.keys())):
        raise ValueError("Missing cohort or unmatched participant horizons")
    groups = {name: {} for name in sorted(expected)}
    windows = {name: [0, 0, 0] for name in groups}
    for key in sorted(left):
        if paired and left[key][:2] != right[key][:2]:
            raise ValueError("Mismatched origin count or fingerprint")
        name, person, horizon = key
        col = HORIZONS.index(horizon)
        value = left[key][2] - right[key][2] if paired else left[key][2]
        groups[name].setdefault(person, [np.nan] * 3)[col] = value
        windows[name][col] += left[key][0]
    if paired and any(min(counts) == 0 for counts in windows.values()):
        raise ValueError("Missing cohort-horizon support")

    rng = np.random.default_rng(int(seed))
    cohorts = {}
    total = np.zeros((draws, 3))
    points, sizes = [], []
    for name, people in groups.items():
        values = np.asarray(list(people.values()))
        support = np.isfinite(values).sum(axis=0)
        point = np.divide(np.nansum(values, axis=0), support,
                          out=np.full(3, np.nan), where=support > 0)
        samples = _resample(values, rng, draws)
        cohorts[name] = dict(people=support.tolist(), windows=windows[name],
                             **_report(point, samples, support, paired))
        points.append(point)
        sizes.append(support)
        total += samples
    macro = _report(np.mean(points, axis=0), total / len(groups), np.min(sizes, axis=0), paired)
    label = {"contrast": "A - B"} if paired else {"estimand": "RMSE"}
    return dict(**label, horizons_minutes=list(HORIZONS), seed=int(seed),
                draws=int(draws), cohorts=cohorts, macro=macro)
