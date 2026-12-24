"""Exact parity with the frozen CPU event and threshold references."""
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from trainers import event_sweep as fast
from trainers import validation_threshold as ref
from trainers.native_events import MINUTE, evaluate_events, _segments


GRID = [1., .5, .25, 0., .5, .75, np.nextafter(.5, 1.)]


def recording(cadence, seed, size=350):
    rng = np.random.default_rng(seed)
    steps = np.full(size, cadence * MINUTE, dtype=np.int64)
    steps[::11] += 2 * MINUTE
    steps[::13] -= 2 * MINUTE
    steps[::47] += 5 * MINUTE + 1
    steps[::17] -= 1
    y = np.repeat(rng.choice([60., 70., 100., 180., 190.], size//5+1), 5)[:size]
    y[28::71] = np.nan
    y[41::97] = 0.
    p = rng.choice([0., .25, .5, .75, 1., np.nan], size)
    return ref.Visit("validation", "A", "p", "v", steps.cumsum(), y, p, cadence)


class SweepTests(unittest.TestCase):
    def parity(self, row, direction="low", strict=False, sensitivity=False, grid=GRID):
        opts = dict(direction=direction, cadence_minutes=row.cadence_minutes,
                    strict=strict, sensitivity=sensitivity)
        args = (row.times_ns, row.glucose, row.scores)
        results = list(fast.evaluate_sweep(*args, thresholds=grid, **opts))
        self.assertEqual([t for t, _ in results], sorted(set(grid)))
        for cut, actual in results:
            expected = evaluate_events(*args, threshold=cut, **opts)
            self.assertEqual(actual, expected)
            self.assertEqual(actual.summary(), expected.summary())

    def test_chronological_matching_can_credit_an_earlier_reminder(self):
        times = np.arange(37, dtype=np.int64) * 5 * MINUTE
        for direction, value in (("low", 65.), ("high", 190.)):
            glucose = np.full(len(times), 100.)
            glucose[7:10] = glucose[13:16] = value
            scores = np.full(len(times), .01)
            scores[glucose == value] = np.nan
            scores[[0, 6]] = [.85, .80]
            args = times, glucose, scores
            results = dict(fast.evaluate_sweep(*args, direction=direction, thresholds=[.80, .85]))
            self.assertEqual(results[.80].matches, ((0, 7), (6, 13)))
            self.assertEqual(results[.85].matches, ((0, 7),))
            for cutoff, result in results.items():
                self.assertEqual(result, evaluate_events(*args, direction=direction, threshold=cutoff))

    def test_irregular_and_strict_all_fields(self):
        for cadence, direction, strict, sensitivity, seed in product(
                (5, 15), ("high", "low"), (True, False), (True, False), range(5)):
            self.parity(recording(cadence, seed), direction, strict, sensitivity)

    def test_boundaries_censoring_and_recovery(self):
        for cadence, n in ((5, 3), (15, 2)):
            row = recording(cadence, 2, 64)
            row.times_ns[:] = np.arange(64) * cadence * MINUTE
            row.glucose[:] = 100.
            row.scores[:] = .5
            row.glucose[:n] = 60.
            for i in (8, 15, 29, 42, 61):
                row.glucose[i:i+n] = 60.
            row.glucose[22] = np.nan
            row.scores[30:34] = np.nan
            self.parity(row)
            self.parity(row, sensitivity=True)
            for delta in (-1, 0, 1):
                times = row.times_ns.copy()
                times[6:] += delta
                self.parity(replace(row, times_ns=times))

    def test_empty_unexposed_and_all_missing(self):
        for size in (0, 1, 2, 3, 14, 15, 50):
            row = recording(5, 3, size)
            self.parity(row)
            row.scores[:] = np.nan
            self.parity(row)
            row.glucose[:] = np.nan
            self.parity(row)

    def test_selector_complete_report_and_single_scan(self):
        rows = [recording(5, 7), replace(recording(15, 14), visit="second"),
                replace(recording(5, 4), person="q"), replace(recording(15, 1), cohort="B")]
        for direction, budget in product(("low", "high"), (0., 1., 100.)):
            opts = dict(thresholds=GRID, direction=direction, false_alerts_per_day=budget,
                        expected_cohorts={"A", "B"})
            with patch.object(fast, "_segments", wraps=_segments) as segments:
                report = fast.select_threshold(iter(rows), **opts)
                self.assertEqual(segments.call_count, len(rows))
            self.assertEqual(report, ref.select_threshold(rows, **opts))

    def test_disables_and_ties(self):
        opts = dict(direction="low", thresholds=[.6, .8, .5], false_alerts_per_day=0.,
                    expected_cohorts={"A"})
        row = recording(5, 1, 40)
        row.glucose[:] = 100.
        row.times_ns[:] = np.arange(40) * 5 * MINUTE
        row.scores[:] = 0.
        for reason in ("no_events", "no_detections", None, "no_feasible_cutoff", "no_exposure"):
            if reason == "no_detections":
                row.glucose[6:9] = 60.
            elif reason is None:
                row.scores[0] = .8
            elif reason == "no_feasible_cutoff":
                row.scores[19] = 1.
            elif reason == "no_exposure":
                row.scores[:] = np.nan
            result = fast.select_threshold([row], **opts)
            self.assertEqual(result, ref.select_threshold([row], **opts))
            self.assertEqual(result["reason"], reason)
            if reason:
                with self.assertRaisesRegex(ValueError, reason):
                    fast.select_threshold([row], allow_disable=False, **opts)
            else:
                self.assertEqual(result["selected"]["threshold"], .8)

    def test_chunk_crossing_and_time_extremes(self):
        row = recording(5, 0, 65560)
        row.glucose[:] = 100.
        row.scores[:] = 1.
        times = np.arange(len(row.scores)) * 5 * MINUTE
        self.parity(replace(row, times_ns=times + (np.iinfo(np.int64).max - int(times[-1]))),
                    grid=[1.])

    def test_invalid_inputs_rejected(self):
        row = recording(5, 1)
        opts = dict(direction="low", thresholds=GRID, false_alerts_per_day=1.,
                    expected_cohorts={"A"})
        for bad in (replace(row, partition="test"), replace(row, cadence_minutes=10),
                    replace(row, scores=row.scores[:-1]), replace(row, times_ns=-row.times_ns),
                    replace(row, scores=np.full(len(row.scores), 2.))):
            with self.assertRaises(ValueError):
                fast.select_threshold([bad], **opts)
        for changes in (dict(thresholds=[]), dict(thresholds=[True]), dict(strict=1),
                        dict(false_alerts_per_day=-1), dict(expected_cohorts={"B"})):
            with self.assertRaises(ValueError):
                fast.select_threshold([row], **{**opts, **changes})
