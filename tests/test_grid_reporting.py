"""Synthetic pair accounting, validation support and optional pinned adapter."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase, mock
import os

import numpy as np

from test_grid_pairs import series, windows, forecasts
from trainers.grid_adapter import _counts, _resolve, _backend
from trainers.grid_pairs import iter_grid_pairs
from trainers.grid_reporting import grid_report
from trainers.paired_rmse import HORIZONS, ParticipantStats


def fixture():
    # One person with two visits, one with a single shorter visit.
    other = series(n=60)
    other.record = replace(other.record, person="other")
    data = windows(series(), series(visit="second", day=2), other)
    values = forecasts(data)
    values[-len(other.origins):, [5, 11, 23]] = -2.
    values.flags.writeable = False
    participants = []
    totals = []
    for i, h in enumerate(HORIZONS):
        start, observed, errors = 0, {}, {}
        for s in data.series:
            y = np.array([s.targets(t)[0][h // 5-1] for t in s.origins], "f")
            p = values[start:start+len(y), h // 5-1]
            key = s.record.person
            observed[key] = observed.get(key, 0) + int(np.isfinite(y).sum())
            errors[key] = errors.get(key, 0.) + np.nansum((p-y)**2)
            start += len(y)
        totals.append(sum(observed.values()))
        for key in observed:
            participants.append(ParticipantStats("T1DEXI", key, h, errors[key], observed[key], "test"))
    report = dict(cohorts={"T1DEXI": dict(people=[2]*3, windows=totals)})
    return data, values, dict(participants=participants, report=report)


def all_accurate(batch, backend):
    valid = (batch.forecast > 0).all(1)
    counts = np.zeros((3, 5), np.int64)
    counts[1, 0], counts[1, 4] = valid.sum(), (~valid).sum()
    return counts, np.zeros(3, np.int64)


class GridReporting(TestCase):
    @mock.patch("trainers.grid_reporting._counts", all_accurate)
    @mock.patch("trainers.grid_reporting._backend", lambda: None)
    def test_visit_pooling_chunks_and_empty_ranges(self):
        data, values, args = fixture()
        small = grid_report(data, values, chunk=3, **args)
        three = values[:, [5, 11, 23]]
        three.flags.writeable = False
        self.assertEqual(small, grid_report(data, three, **args))
        for h in HORIZONS:
            entry = small["cohorts"]["T1DEXI"]["horizons"][str(h)]
            self.assertEqual(entry["all"]["people"], 2)
            self.assertTrue(entry["all"]["sparse"])
            self.assertEqual(entry["all"]["fractions"]["AP"], .5)
            self.assertEqual(entry["all"]["ep_upper"], .5)
            self.assertEqual(entry["gt70_le180"], entry["all"])
            self.assertIsNone(entry["le70"]["fractions"])
            self.assertEqual(entry["gt180"]["people"], 0)
            self.assertEqual(entry["measured"]-entry["all"]["pairs"], 3)

    @mock.patch("trainers.grid_reporting._counts", all_accurate)
    @mock.patch("trainers.grid_reporting._backend", lambda: None)
    def test_replay_inconsistent_support(self):
        data, values, args = fixture()
        for bad in (values.copy(), values[::-1], values[:-1]):
            with self.assertRaises(ValueError):
                grid_report(data, bad, **args)
        for bad in (args["participants"][:-1], args["participants"]*2):
            with self.assertRaises(ValueError):
                grid_report(data, values, participants=bad, report=args["report"])
        args["report"]["cohorts"]["T1DEXI"]["windows"][0] += 1
        with self.assertRaises(ValueError):
            grid_report(data, values, **args)

    def test_multiple_active_cells(self):
        table = np.full((3, 8, 5), -1, "i1")
        table[0, :3, 0] = [0, 0, 1]
        regions = np.zeros(2, int)
        points = np.array([[1, 0, 0, 0, 0]]*2, bool)
        rates = np.zeros((2, 8), bool)
        rates[:, 0] = True
        rates[0, 1], rates[1, 2] = True, True
        raw = [3, 1] + [0]*7
        labels, multiple = _resolve(regions, points, rates, table, raw)
        np.testing.assert_array_equal(labels, [0, 3])
        np.testing.assert_array_equal(multiple, [True, True])
        with self.assertRaises(ValueError):
            _resolve(regions, points, rates, table, [0]*9)
        rates[0, :] = False
        with self.assertRaises(ValueError):
            _resolve(regions, points, rates, table, [1, 1]+[0]*7)

    def test_nonpositive_and_finite(self):
        data, values, _ = fixture()
        b = next(iter_grid_pairs(data, values))
        a = np.array([[74, 70], [90, 180], [177, 181]], float)
        p = np.array([[0, 80], [-1, 90], [100, -2]], float)
        result, _ = _counts(replace(b, actual=a, forecast=p), None)
        np.testing.assert_array_equal(result[:, 4], [1, 1, 1])
        p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            _counts(replace(b, actual=a, forecast=p), None)


if os.environ.get("VERIFY_PINNED_CGEGA") == "1":
    class ExternalGrid(TestCase):
        def test_separators_thresholds_boundary_and_nonpositive(self):
            api = _backend()
            for cadence in (5, 15):
                a = np.array([[65, 70], [182, 180], [180, 181], [31, 32],
                              [160-4*cadence, 160], [160+4*cadence, 160]], float)
                p = a.copy()
                p[3, 0] = -2.
                p[4:, 0] = [160-cadence, 160+cadence]
                b = SimpleNamespace(actual=a, forecast=p, cadence_minutes=cadence)
                scores, overlaps = _counts(b, api)
                np.testing.assert_array_equal(overlaps, [0, 2, 0])
                np.testing.assert_array_equal(scores, [[1, 0, 0, 0, 1],
                                                       [1, 0, 0, 2, 0], [1, 0, 0, 0, 0]])
                together = np.zeros_like(scores)
                for i in range(len(p)):
                    row = SimpleNamespace(actual=a[i:i+1], forecast=p[i:i+1], cadence_minutes=cadence)
                    together += _counts(row, api)[0]
                np.testing.assert_array_equal(scores, together)

        def test_full_replay(self):
            data, values, args = fixture()
            small = grid_report(data, values, chunk=17, **args)
            self.assertEqual(small, grid_report(data, values, **args))
