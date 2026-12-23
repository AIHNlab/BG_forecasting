"""Two-sided sign flips for fixed, paired participant RMSEs.

The null requires independent participant clusters with joint sign symmetry
across horizons (e.g. exchangeable model labels within each participant).
This is stronger than a zero mean. Condition on measured support and the
frozen models. Never append training seeds as participants. Use one fixed
prediction set per side, or aggregate seeds upstream under a locked protocol.
Prespecify the family, Monte Carlo size and random seed before viewing results.
"""
from collections.abc import Mapping
from fractions import Fraction
import math

import numpy as np

from trainers.paired_rmse import HORIZONS, _index, _integer, holm


ENDPOINTS = tuple(map(str, HORIZONS)) + ("mean",)
EXACT_LIMIT = 16


def _paired(a, b, expected):
    left, right = _index(a), _index(b)
    if not expected or {key[0] for key in left} != expected or left.keys() != right.keys():
        raise ValueError("Missing cohort or unmatched participant horizons")
    people = {}
    support = {name: [0] * len(HORIZONS) for name in expected}
    for key in sorted(left):
        if left[key][:2] != right[key][:2]:
            raise ValueError("Mismatched origin count or fingerprint")
        cohort, person, horizon = key
        col = HORIZONS.index(horizon)
        support[cohort][col] += 1
        people.setdefault((cohort, person), [0.] * len(HORIZONS))[col] = left[key][2] - right[key][2]
    minimum = [min(x) for x in zip(*support.values())]
    if min(minimum) == 0:
        raise ValueError("Missing cohort-horizon support")

    # Absent person-horizons have zero contribution. Denominators are fixed
    # per cohort and horizon, never the number of origins or the size of a seed pool.
    weights = []
    for (cohort, _), delta in people.items():
        row = [Fraction(d) / (n * len(expected)) for d, n in zip(delta, support[cohort])]
        weights.append(row + [sum(row) / len(HORIZONS)])
    return weights, minimum + [min(minimum)]


def _integer_columns(weights):
    # Rescale each column to integers for exact inclusive ties on the computed
    # binary64 differences.
    columns = []
    for column in zip(*weights):
        scale = math.lcm(*(x.denominator for x in column))
        columns.append([int(x * scale) for x in column])
    return columns


def _exact(weights):
    # Gray-code order changes just one cluster per draw.
    columns = _integer_columns(weights)
    observed = [sum(c) for c in columns]
    current = observed.copy()
    hits = [1] * len(columns)
    for i in range(1, 1 << len(weights)):
        bit = (i & -i).bit_length() - 1
        step = 2 if i & (2 << bit) else -2
        for j, column in enumerate(columns):
            current[j] += step * column[bit]
            hits[j] += abs(current[j]) >= abs(observed[j])
    return hits


def _monte_carlo(weights, draws, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    matrix = np.asarray(weights, dtype=np.float64)
    observed = np.abs(matrix.sum(axis=0))
    # Floating-point ties near the boundary are checked exactly. Skip columns
    # with zero observed contrast because every sign vector is extreme.
    bounds = np.finfo(float).eps * (4 * len(weights) + 8) * np.abs(matrix).sum(axis=0)
    hits = np.zeros(len(ENDPOINTS), dtype=np.int64)
    columns = _integer_columns(weights)
    thresholds = [abs(sum(col)) for col in columns]
    nonzero = [[(i, x) for i, x in enumerate(col) if x] for col in columns]
    for start in range(0, draws, 512):
        size = min(512, draws - start)
        signs = rng.integers(0, 2, (size, len(weights)), dtype=np.int8) * 2 - 1
        diffs = np.abs(signs @ matrix) - observed
        for j, threshold in enumerate(thresholds):
            if threshold == 0:
                hits[j] = draws
                continue
            hits[j] += np.count_nonzero(diffs[:, j] > bounds[j])
            ties = np.flatnonzero(np.abs(diffs[:, j]) <= bounds[j])
            for k in ties:
                signed = sum(x if signs[k, i] > 0 else -x for i, x in nonzero[j])
                hits[j] += abs(signed) >= threshold
    return hits.tolist()


def sign_flip(a, b, *, expected_cohorts, draws=49999, seed=42):
    """Return A minus B by horizon and their equal-weight arithmetic mean.

    Any singleton cohort-horizon suppresses inference for the whole comparison.
    MC error is the plug-in standard error of the corrected estimate, plus a
    worst-case standard deviation bound valid even with zero or all tail hits.
    Neither measures uncertainty in the original participant sample.
    """
    if (isinstance(expected_cohorts, str) or not _integer(seed) or seed < 0
            or not _integer(draws) or draws < 1):
        raise ValueError("Invalid sign-flip design")
    weights, minimum = _paired(a, b, set(expected_cohorts))
    n = len(weights)
    if min(minimum) < 2:
        method, size, counts = "singleton", 0, [None] * len(ENDPOINTS)
    elif n <= EXACT_LIMIT:
        method, size, counts = "exact", 1 << n, _exact(weights)
    else:
        method, size = "monte_carlo", int(draws)
        counts = _monte_carlo(weights, size, int(seed))
    mc = method == "monte_carlo"
    results = {}
    for name, column, count, support in zip(ENDPOINTS, zip(*weights), counts, minimum):
        p = se = None
        if mc:
            p = (count + 1) / (size + 1)
            q = count / size
            se = math.sqrt(size * q * (1 - q)) / (size + 1)
        elif size:
            p = count / size
        results[name] = dict(difference=float(sum(column)), min_people=support,
                             extreme=count, p=p, mc_se=se)
    return dict(contrast="A - B", method=method, participants=n, draws=size,
                seed=int(seed) if mc else None, mc_resolution=1/(size+1) if mc else None,
                mc_se_bound=math.sqrt(size)/(2*(size+1)) if mc else None,
                endpoints=results)


def holm_family(comparisons, *, planned, expected_cohorts, draws=49999, seed=42):
    """Apply Holm once to the prespecified (comparison label, endpoint) pairs.

    comparisons maps each planned label to (rows_a, rows_b). Endpoints are
    '30', '60', '120' or 'mean'. Only planned tests are returned. Unavailable
    tests retain a family slot at p=1 internally and return no p-value.
    """
    plan = tuple(planned)
    if (not isinstance(comparisons, Mapping) or not plan or isinstance(expected_cohorts, str)
            or any(not isinstance(item, tuple) or len(item) != 2
                   or not isinstance(item[0], str) or not item[0].strip()
                   or item[1] not in ENDPOINTS for item in plan)
            or len(set(plan)) != len(plan) or {name for name, _ in plan} != set(comparisons)):
        raise ValueError("Supply exactly the prespecified comparisons and unique endpoints")
    expected = set(expected_cohorts)
    tests, cache = [], {}
    for name, endpoint in plan:
        if name not in cache:
            a, b = comparisons[name]
            cache[name] = sign_flip(a, b, expected_cohorts=expected, draws=draws, seed=seed)
        report = cache[name]
        meta = {k: v for k, v in report.items() if k != "endpoints"}
        tests.append(dict(comparison=name, endpoint=endpoint, **meta, **report["endpoints"][endpoint]))
    adjusted = holm([1. if row["p"] is None else row["p"] for row in tests])
    for row, value in zip(tests, adjusted):
        row["p_holm"] = None if row["p"] is None else value
    return dict(family_size=len(tests), tests=tests)
