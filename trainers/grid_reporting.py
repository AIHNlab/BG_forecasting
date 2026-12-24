"""Descriptive CG-EGA on verified, complete, ordered model outputs.

Authenticate the immutable input inventory, row order, model and predictions
outside this module. Never pass sampled/perturbed predictions or mix partitions.
The support and squared-error replay detects ordinary ordering bugs but cannot
replace upstream identity checks. No participant information leaves this API.
"""
from collections import defaultdict
from itertools import chain
import math

import numpy as np

from data.windows import STEP, nearest
from trainers.grid_adapter import LABELS, RANGES, _backend, _counts
from trainers.grid_pairs import iter_grid_pairs
from trainers.paired_rmse import HORIZONS, ParticipantStats


def _require(ok):
    if not ok:
        raise ValueError("Inconsistent descriptive forecast support")


def _check_errors(data, predictions, participants):
    """Match all measured single points to the paired RMSE pass, before scoring."""
    rows = {}
    for row in participants:
        _require(type(row) is ParticipantStats and row.minutes in HORIZONS and row.count > 0
                 and math.isfinite(row.squared_error_sum) and row.squared_error_sum >= 0)
        key = (row.cohort, row.participant, row.minutes)
        _require(key not in rows)
        rows[key] = row
    _require(rows)
    offset = 0
    computed = defaultdict(list)
    for s in data.series:
        block = predictions[offset:offset+len(s.origins)]
        offset += len(block)
        for k, minutes in enumerate(HORIZONS):
            j = nearest(s.times, s.origins + (minutes // 5)*STEP, data.cfg.target_seconds*1e9)
            keep = j >= 0
            if keep.any():
                # Metrics and participant sums use the float32 future tensors.
                # The grid itself uses unrounded native reference observations.
                y = s.values[j[keep]].astype(np.float32).astype(np.float64)
                p = block[keep, k if block.shape[1] == 3 else minutes // 5 - 1]
                squared = np.square(p.astype(np.float64) - y)
                computed[s.cohort, s.record.person, minutes].append((len(y), float(squared.sum())))
    _require(offset == len(data) and rows.keys() == computed.keys())
    for key, parts in computed.items():
        _require(rows[key].count == sum(n for n, _ in parts)
                 and math.isclose(rows[key].squared_error_sum, math.fsum(x for _, x in parts),
                                  rel_tol=1e-12, abs_tol=1e-10))


def _cell(counts, overlaps):
    """Equal weight by contributing person, after pooling all their visits."""
    n = counts.sum(axis=1)
    use = n > 0
    people = int(use.sum())
    values = counts.sum(axis=0)
    rates = None
    if people:
        fractions = counts[use] / n[use, None]
        rates = dict(zip(LABELS, fractions.mean(axis=0).tolist()))
        _require(math.isclose(sum(rates.values()), 1.))
    return dict(people=people, sparse=0 < people < 10, pairs=int(n.sum()),
                counts=dict(zip(LABELS, values.tolist())), multiple_cells=int(overlaps.sum()),
                fractions=rates, ep_upper=None if not people else float(fractions[:, 2:].sum(1).mean()))


def _summarize(batches, backend, expected):
    groups = defaultdict(dict)
    cadence = {}
    for batch in batches:
        name, h = batch.cohort, batch.horizon_minutes
        _require(h in HORIZONS and batch.cadence_minutes in (5, 15)
                 and cadence.setdefault(name, batch.cadence_minutes) == batch.cadence_minutes)
        person = batch.visit_key[1]
        people = groups[name, h]
        if person not in people:
            people[person] = (np.zeros(5, np.int64), np.zeros((3, 5), np.int64), np.zeros(3, np.int64))
        support, scores, overlaps = people[person]
        numbers = [batch.origins, batch.measured_points, batch.no_predecessor,
                   batch.origin_gap, batch.reference_gap]
        _require(min(numbers) >= 0 and numbers[0] >= numbers[1] == batch.pairs + sum(numbers[2:]))
        support += numbers
        counts, multiple = _counts(batch, backend)
        scores += counts
        overlaps += multiple
    _require(set(cadence) == set(expected) and cadence)
    result = {}
    for name in sorted(cadence):
        report = result[name] = dict(cadence_minutes=cadence[name], horizons={})
        for k, h in enumerate(HORIZONS):
            people = groups[name, h]
            _require(people)
            support, counts, overlaps = (np.stack(x) for x in zip(*people.values()))
            eligible = int((support[:, 1] > 0).sum())
            _require(eligible == expected[name]["people"][k]
                     and int(support[:, 1].sum()) == expected[name]["windows"][k])
            entry = dict(zip(("origins", "measured", "no_predecessor", "origin_gap", "reference_gap"),
                             support.sum(axis=0).tolist()))
            entry["people_measured"] = eligible
            entry["all"] = _cell(counts.sum(axis=1), overlaps.sum(axis=1))
            _require(entry["all"]["pairs"] == entry["measured"] - sum(
                entry[item] for item in ("no_predecessor", "origin_gap", "reference_gap")))
            for i, region in enumerate(RANGES):
                entry[region] = _cell(counts[:, i], overlaps[:, i])
            report["horizons"][str(h)] = entry
    return result


def grid_report(data, predictions, *, participants, report, chunk=8192):
    """Use a trusted, pinned optional backend. Return aggregate counts and fractions."""
    _require(type(predictions) is np.ndarray and not predictions.flags.writeable
             and predictions.dtype in (np.float32, np.float64)
             and predictions.shape in ((len(data), 3), (len(data), 24))
             and type(chunk) is int and 0 < chunk <= 65536)
    batches = iter_grid_pairs(data, predictions, chunk=chunk)
    # Run the schema and eligibility checks before replaying any predictions.
    first = next(batches)
    _check_errors(data, predictions, participants)
    result = _summarize(chain((first,), batches), _backend(), report["cohorts"])
    return dict(partition=data.partition, cohorts=result)
