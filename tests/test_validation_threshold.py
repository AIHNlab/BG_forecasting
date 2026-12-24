"""Synthetic validation fixtures only."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from trainers.native_events import MINUTE, evaluate_events
from trainers.validation_threshold import Visit, select_threshold


def visit(cohort="A", person="private", key="v", *, event=True, hit=.8, extra=.0):
    y = np.full(40, 100.)
    if event:
        y[6:9] = 60.
    scores = np.zeros(40)
    scores[0], scores[18] = hit, extra
    return Visit("validation", cohort, person, key, np.arange(40)*5*MINUTE, y, scores, 5)


def choose(rows, grid=(.5,), budget=0, **kwargs):
    return select_threshold(rows, direction="low", thresholds=grid,
                            false_alerts_per_day=budget,
                            expected_cohorts={r.cohort for r in rows}, **kwargs)


class ThresholdTests(unittest.TestCase):
    def test_pool_visits_then_equal_people_then_equal_cohorts(self):
        rows = [visit(), visit(key="second", hit=0), visit(person="other"),
                visit("B", hit=0), visit("C", event=False, hit=0)]
        result = choose(rows)
        chosen = result["selected"]
        self.assertEqual(chosen["people"], 4)
        self.assertEqual(chosen["cohorts"]["A"]["sensitivity"], .75)
        self.assertEqual(chosen["sensitivity"], .375)
        self.assertIsNone(chosen["cohorts"]["C"]["sensitivity"])
        self.assertNotIn("private", json.dumps(result, allow_nan=False))
        self.assertEqual(result, choose(rows[::-1]))

    def test_discrete_budget_common_eligibility_and_ties(self):
        row = visit(extra=.5)
        result = choose([row], [.9, .5, .8, .6, .8], 100)
        self.assertEqual(result["selected"]["threshold"], .8)
        self.assertEqual(result, choose([row], [.5, .6, .8, .9], 100))
        self.assertEqual(len({r["eligible_person_days"] for r in result["candidates"]}), 1)
        self.assertEqual([r["matched"] for r in result["candidates"]], [1, 1, 1, 0])
        rate = result["candidates"][0]["false_per_day"]
        self.assertFalse(choose([row], budget=rate)["disabled"])
        self.assertEqual(choose([row], budget=np.nextafter(rate, 0))["reason"], "no_feasible_cutoff")

    def test_event_free_false_alerts_and_elapsed_person_days(self):
        a, b = visit(), visit("B", event=False)
        b.times_ns[1:] += MINUTE
        chosen = choose([a, b], budget=100)["selected"]
        self.assertEqual(chosen["false_alerts"], 1)
        self.assertEqual(chosen["sensitivity"], 1.)
        # 26 exposed slots minus active indices 8..10 in A, 26 in B plus jitter.
        self.assertAlmostEqual(chosen["false_per_day"], 1440 / (23*5 + 26*5 + 1))
        self.assertTrue(choose([a, b])["disabled"])

    def test_off_is_distinct_from_probability_one(self):
        cases = [(visit(event=False), "no_events"), (visit(hit=0), "no_detections"),
                 (visit(hit=1, extra=1), "no_feasible_cutoff"),
                 (replace(visit(), scores=np.full(40, np.nan)), "no_exposure")]
        for row, reason in cases:
            grid = [1.] if row.scores[0] == 1 else [.5]
            result = choose([row], grid)
            self.assertEqual(result["reason"], reason)
            self.assertTrue(result["disabled"])
            self.assertIsNone(result["selected"]["threshold"])
            self.assertEqual(result["selected"]["false_alerts"], 0)
            with self.assertRaisesRegex(ValueError, reason):
                choose([row], grid, allow_disable=False)

    def test_require_explicit_policy(self):
        with self.assertRaises(TypeError):
            select_threshold([visit()], direction="low", thresholds=[.5], expected_cohorts={"A"})
        for bad in (True, -1, float("inf"), float("nan"), None):
            with self.assertRaises(ValueError):
                choose([visit()], budget=bad)
        for grid in ([], [1.1], [-.1], [np.nan]):
            with self.assertRaises(ValueError):
                choose([visit()], grid)

    def test_fail_closed_before_evaluation(self):
        with patch("trainers.validation_threshold.evaluate_events") as evaluate:
            for role in ("test", "train", "holdout"):
                with self.assertRaises(ValueError):
                    choose([visit(), replace(visit(key="b"), partition=role)])
            for rows in ([], [visit(), visit()], [visit("Shanghai_T1DM")]):
                with self.assertRaises(ValueError):
                    choose(rows)
            with self.assertRaises(ValueError):
                select_threshold([visit()], direction="low", thresholds=[.5],
                                 expected_cohorts={"A", "B"}, false_alerts_per_day=0)
            evaluate.assert_not_called()

    def test_changed_eligibility_rejected(self):
        def changed(*args, **kwargs):
            result = evaluate_events(*args, **kwargs)
            return replace(result, eligible_onsets=(7,)) if kwargs["threshold"] > .5 else result
        with patch("trainers.validation_threshold.evaluate_events", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Eligibility"):
                choose([visit()], [.5, .7])

    def test_high_and_sparse_fifteen_minute(self):
        row = visit()
        row.glucose[6:9] = 200.
        row.scores[:] = np.nan
        row.scores[2] = .7
        row = replace(row, times_ns=row.times_ns*3, cadence_minutes=15)
        result = select_threshold([row], direction="high", thresholds=[.7, .8],
                                  expected_cohorts={"A"}, false_alerts_per_day=0, strict=True)
        self.assertEqual(result["selected"]["matched"], 1)
        self.assertEqual(result["selected"]["eligible_person_days"], 15/1440)

    def test_refractory_changes_detection_at_higher_cutoff(self):
        row = visit(event=False, hit=.4)
        row.glucose[15:18] = 60.
        row.scores[4] = .8
        result = choose([row], [.4, .8, .9], budget=100)
        self.assertEqual([r["matched"] for r in result["candidates"]], [0, 1, 0])
        self.assertEqual(result["selected"]["threshold"], .8)
