"""Synthetic CPU-only tests for the standalone event evaluator."""
import unittest

import numpy as np

from trainers.native_events import MINUTE, evaluate_events


def evaluate(y, alarms=(), *, cadence=5, direction="low", sensitivity=False, scores=None):
    if scores is None:
        scores = np.zeros(len(y))
        scores[list(alarms)] = .5
    return evaluate_events(np.arange(len(y)) * cadence * MINUTE, y, scores,
                           direction=direction, threshold=.5, cadence_minutes=cadence,
                           sensitivity=sensitivity)


class NativeEventTests(unittest.TestCase):
    def test_strict_thresholds_brief_recovery_and_sensitivity(self):
        for direction, edge, out in (("low", 70, 69), ("high", 180, 181)):
            y = [edge] * 5 + [out] * 3 + [edge] * 2 + [out] * 4 + [edge] * 3 + [out] * 4
            main = evaluate(y, direction=direction)
            self.assertEqual(main.episodes, ((5, 14), (17, None)))
            self.assertEqual(main.summary()["unrecovered"], 1)
            alt = evaluate(y, direction=direction, sensitivity=True)
            self.assertEqual(alt.episodes, ((10, None),))

    def test_four_reading_confirmation_at_sixty_minutes(self):
        y = [100] * 12 + [65] * 4
        short = evaluate(y[:-1], [0], sensitivity=True)
        self.assertFalse(short.episodes)
        self.assertEqual(short.summary()["censored_alarms"], 1)
        complete = evaluate(y, [0], sensitivity=True)
        self.assertEqual(complete.lead_minutes, (60,))
        self.assertEqual(complete.summary()["exposure_minutes"], 5)
        self.assertEqual(complete.summary()["sensitivity"], 1.)

    def test_native_fifteen_minutes(self):
        y = [100] * 4 + [60, 60, 90, 60, 60, 90, 90, 60, 60] + [100] * 8
        for sensitivity in (False, True):
            result = evaluate(y, [0, 1, 2, 6, 10], cadence=15, sensitivity=sensitivity)
            self.assertEqual(result.episodes, ((4, 9), (11, 13)))
            self.assertEqual(result.issued, (0, 2, 10))
            self.assertEqual(result.matches, ((0, 4), (10, 11)))
            self.assertEqual(result.lead_minutes, (60, 15))
            self.assertEqual(result.summary()["false_alarms"], 1)

    def test_one_to_one_earliest_pair_and_strict_lead(self):
        y = np.full(40, 100.)
        y[6:9] = y[12:15] = 60
        result = evaluate(y, [0, 6, 12])
        self.assertEqual(result.matches, ((0, 6), (6, 12)))
        self.assertEqual(result.summary()["false_alarms"], 1)
        same = evaluate(y, [12])
        self.assertFalse(same.matches)
        self.assertEqual(same.summary()["missed"], 2)
        y[6:9] = 100
        duplicate = evaluate(y, [0, 6])
        self.assertEqual(duplicate.matches, ((0, 12),))
        self.assertEqual(duplicate.summary()["precision"], .5)
        y[12] = 100
        y[15] = 60
        self.assertEqual(evaluate(y, [0]).summary()["missed"], 1)

    def test_issue_causality_refractory_and_confirmation_tail(self):
        y = [100] * 12 + [60] * 3
        result = evaluate(y, [0, 5, 6, 12])
        self.assertEqual(result.issued, (0, 6, 12))
        self.assertEqual(result.scored, (0,))
        self.assertEqual(result.matches, ((0, 12),))
        self.assertEqual(result.summary()["exposure_minutes"], 5)
        self.assertEqual(result.summary()["refractory_suppressed"], 1)
        self.assertEqual(result.summary()["censored_alarms"], 2)
        # Every prefix gives the same issuance, including at a pending onset.
        for n in range(1, len(y)):
            partial = evaluate(y[:n], [a for a in (0, 5, 6, 12) if a < n])
            self.assertEqual(partial.issued, tuple(i for i in result.issued if i < n))
            self.assertFalse(partial.scored)

    def test_missing_rows_and_irregular_timestamps_break_coverage(self):
        y = np.full(35, 100.)
        y[4:6] = y[7:10] = 60
        y[6] = np.nan
        result = evaluate(y, [3, 6, 10, 12])
        self.assertEqual(result.segments, 2)
        self.assertEqual(result.left_censored, 1)
        self.assertEqual(result.issued, (3, 12))
        self.assertEqual(result.scored, (12,))
        self.assertFalse(result.episodes)
        keep = np.isfinite(y)
        t = np.arange(len(y)) * 5 * MINUTE
        for shift in (0, -5 * MINUTE + 1):
            times = t[keep].copy()
            times[6:] += shift
            other = evaluate_events(times, y[keep], np.zeros(keep.sum()),
                                    direction="low", threshold=.5, strict=True)
            self.assertEqual(other.segments, 2)
            self.assertFalse(other.episodes)

    def test_refractory_persists_across_gaps(self):
        y = [100, np.nan] + [100] * 25
        result = evaluate(y, [0, 2, 6])
        self.assertEqual(result.issued, (0, 6))
        self.assertEqual(result.scored, (6,))
        self.assertEqual(result.summary()["false_per_day"], 1440 / 55)

    def test_sparse_forecasts_and_empty_denominators(self):
        y = [100] * 7 + [60] * 3 + [100] * 20
        p = np.full(len(y), np.nan)
        p[7] = .7
        result = evaluate(y, scores=p)
        self.assertEqual(result.summary()["censored_onsets"], 1)
        self.assertIsNone(result.summary()["sensitivity"])
        self.assertEqual(result.summary()["false_alarms"], 1)
        for data in ([], [np.nan], [100]*14, [60]*30):
            summary = evaluate(data).summary()
            for key in ("precision", "sensitivity", "false_per_day"):
                self.assertIsNone(summary[key])

    def test_invalid_input(self):
        for times, scores in (([1, 1], [0, 1]), ([2, 1], [0, 1]), ([1, 2], [2, 0]),
                              ([1, 2], [0]), ([1., 2.], [0, 1])):
            with self.assertRaises(ValueError):
                evaluate_events(times, [100, 100], scores, direction="low", threshold=.5)


class JitterTests(unittest.TestCase):
    def score(self, times, y=None, alarms=(0,), **kwargs):
        if y is None:
            y = np.full(len(times), 100.)
        p = np.zeros(len(times))
        p[list(alarms)] = .5
        return evaluate_events(times, y, p, direction="low", threshold=.5, **kwargs)

    def test_interval_limits_gaps_and_strict(self):
        for cadence in (5, 15):
            for sign in (-1, 1):
                t = np.arange(30) * cadence * MINUTE
                t[2:] += sign * 2 * MINUTE
                y = [100, 60, 60, 60] + [100]*26
                kw = dict(cadence_minutes=cadence)
                result = self.score(t, y, **kw)
                self.assertEqual(result.segments, 1)
                self.assertEqual(result.matches, ((0, 1),))
                self.assertEqual(self.score(t, y, strict=True, **kw).segments, 2)
                t[2:] += sign
                split = self.score(t, y, **kw)
                self.assertEqual(split.segments, 2)
                self.assertFalse(split.episodes)
                self.assertFalse(split.scored)
        with self.assertRaises(ValueError):
            self.score([0, MINUTE], strict=1)

    def test_elapsed_hour_not_number_of_rows(self):
        for cadence, interval, onset in ((5, 4, 15), (15, 15, 4)):
            t = np.arange(30) * interval * MINUTE
            y = np.full(len(t), 100.)
            y[onset:onset+3] = 60
            for delta in (-MINUTE//2, 0, 1):
                shifted = t.copy()
                shifted[onset:] += delta
                r = self.score(shifted, y, cadence_minutes=cadence)
                self.assertEqual(r.eligible_onsets, (onset,))
                self.assertEqual(r.lead_minutes, (60 + delta/MINUTE,) if delta <= 0 else ())
                self.assertEqual(r.summary()["false_alarms"], int(delta > 0))
        # Fewer than 12 intervals can also exceed the one-hour horizon.
        t = np.arange(25) * 6 * MINUTE
        y = [100]*11 + [60]*3 + [100]*11
        self.assertFalse(self.score(t, y).matches)

    def test_exposure_tail_and_refractory_clock(self):
        t = np.arange(24) * 5 * MINUTE
        t[1] += MINUTE//2
        t[6] -= 1
        a = (0, 6, 7, 14)
        r = self.score(t, alarms=a)
        self.assertEqual(r.issued, (0, 7, 14))
        self.assertEqual(r.suppressed, 1)
        self.assertEqual(r.scored, (0, 7))
        for stop in range(1, len(t)):
            partial = self.score(t[:stop], alarms=[i for i in a if i < stop])
            self.assertEqual(partial.issued, tuple(i for i in r.issued if i < stop))
        self.assertFalse(self.score(t[:14]).scored)
        first = self.score(t[:15])
        self.assertEqual(first.exposed_slots, 1)
        self.assertEqual(first.summary()["exposure_minutes"], 5.5)
        self.assertEqual(first.summary()["false_per_day"], 1440 / 5.5)
        t[12] -= 1
        self.assertFalse(self.score(t[:15]).scored)

    def test_no_reused_readings_or_cross_gap_matches(self):
        t = np.arange(30) * 5 * MINUTE
        t[2] = t[1] + 1
        y = [100, 60, 60, 60] + [100]*26
        self.assertFalse(self.score(t, y).episodes)
        t[2] = t[1]
        with self.assertRaises(ValueError):
            self.score(t, y)
        t = np.arange(30) * 5 * MINUTE
        t[3:] += 4 * MINUTE
        r = self.score(t, [100]*5 + [60]*3 + [100]*22)
        self.assertEqual(r.eligible_onsets, (5,))
        self.assertFalse(r.matches)
        self.assertFalse(r.scored)

    def test_regular_grid_agrees_with_strict(self):
        for cadence in (5, 15):
            t = np.arange(45) * cadence * MINUTE
            y = [100]*5 + [60]*4 + [100]*10 + [np.nan] + [100]*25
            for sensitivity in (True, False):
                kw = dict(cadence_minutes=cadence, sensitivity=sensitivity)
                self.assertEqual(self.score(t, y, **kw), self.score(t, y, strict=True, **kw))
