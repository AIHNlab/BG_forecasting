"""Synthetic rational ties, differences smaller than a float ULP and budget edges."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

import numpy as np

from trainers import event_sweep, validation_threshold
from trainers.alarm_policy import PolicyBinding, _verify
from trainers.native_events import MINUTE
from trainers.validation_predictions import GRID, PRIMARY
from trainers.validation_threshold import Visit


def visit(name, person, y, p, shift=0):
    t = np.arange(len(y), dtype=np.int64) * 5 * MINUTE
    t[1:] += shift
    return Visit("validation", name, str(person), "v", t, y, p, 5)


def population(rows):
    for name in sorted(PRIMARY - {"Ohio"}):
        rows.append(visit(name, 0, np.full(24, 110.), np.full(24, np.nan)))
    return rows


def evidence(rows, budget):
    # Hand-crafted risk sets exercise exact arithmetic in the sweep and policy
    # verifier. Only actual validation inference may publish a policy.
    binding = PolicyBinding("a"*64, "b"*64, "c"*64, "d"*64, 1, "low", budget)
    result = event_sweep.select_threshold(rows, thresholds=GRID, direction="low",
                                          expected_cohorts=PRIMARY, false_alerts_per_day=budget)
    return binding, json.loads(json.dumps(result, allow_nan=False))


def episodes(sizes, differences, spacing):
    # Each episode can be detected exclusively at .50, exclusively at .80
    # (an earlier false warning at .50 prevents the hit), or at neither.
    rows = []
    for i, (size, delta) in enumerate(zip(sizes, differences)):
        y = np.full(size * spacing, 110.)
        p = np.zeros(len(y))
        for j in range(size):
            start = j * spacing
            y[start+20:start+23] = 60.
            p[start+20:start+23] = np.nan
            if j < abs(delta):
                if delta > 0:
                    p[start+12] = .50
                else:
                    p[start+7], p[start+11] = .50, .80
        rows.append(visit("Ohio", i, y, p))
    return population(rows)


class ExactRankingTests(unittest.TestCase):
    def verify(self, rows, budget, winner, wrong):
        binding, result = evidence(rows, budget)
        self.assertEqual(result["selected"]["threshold"], winner)
        for module in (validation_threshold, event_sweep):
            reduced = module.select_threshold(rows, thresholds=[.50, .80], direction="low",
                                              expected_cohorts=PRIMARY, false_alerts_per_day=budget)
            self.assertEqual(reduced["selected"], result["selected"])
        self.assertEqual(_verify(result, binding).cutoff, winner)
        for case in ("wrong_winner", "bad_ratio", "budget"):
            corrupted = deepcopy(result)
            if case == "wrong_winner":
                corrupted["selected"] = corrupted["candidates"][wrong]
            elif case == "bad_ratio":
                corrupted["candidates"][50]["sensitivity_ratio"] = [1, 0]
            else:
                candidate = corrupted["candidates"][50]
                candidate["feasible"] = not candidate["feasible"]
            with self.assertRaises(ValueError):
                _verify(corrupted, binding)
        return result

    def test_true_tie(self):
        rows = episodes([5, 5], [1, -1], 140)
        # Add two hits shared across both thresholds for the second person.
        p = rows[1].scores
        p[[152, 292]] = .80
        for budget in (.25, .5, 1.):
            result = self.verify(rows, budget, .80, 50)
            a, b = (result["candidates"][i] for i in (50, 80))
            self.assertEqual([a["sensitivity_ratio"], b["sensitivity_ratio"]], [[3, 10]]*2)
            self.assertEqual((a["false_alerts"], b["false_alerts"]), (1, 0))

    def test_real_difference_below_float_resolution(self):
        sizes = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
        differences = [-2, -2, -1, -9, -16, -7, -3, 6, 22, 9, 24, 29, 23]
        result = self.verify(episodes(sizes, differences, 54), 1., .50, 80)
        a, b = (result["candidates"][i] for i in (50, 80))
        self.assertEqual(a["sensitivity"], b["sensitivity"])
        gap = Fraction(*a["sensitivity_ratio"]) - Fraction(*b["sensitivity_ratio"])
        self.assertEqual(gap, Fraction(1, 13 * 102481630431415235))
        self.assertGreater(a["false_alerts"], b["false_alerts"])

    def test_one_nanosecond_either_side_of_budget(self):
        # 256 days of scored exposure plus five blocked and 14 censored slots.
        for budget in (.25, .5, 1.):
            for shift in (-1, 0, 1):
                y = np.full(256 * 288 + 19, 110.)
                p = np.zeros(len(y))
                y[20:23], p[20:23] = 60., np.nan
                p[10] = .80
                p[40 + 10*np.arange(int(256*budget))] = .80
                rows = population([visit("Ohio", 0, y, p, shift)])
                if budget == .5 and shift == -1:
                    # All probabilities above .80 miss the event. At .80 the
                    # rounded rate equals the budget, but it is infeasible.
                    binding, result = evidence(rows, budget)
                    self.assertEqual(_verify(result, binding).reason, "no_detections")
                    result["candidates"][80]["feasible"] = True
                    with self.assertRaises(ValueError):
                        _verify(result, binding)
                for module in (validation_threshold, event_sweep):
                    result = module.select_threshold(rows, thresholds=[.80], direction="low",
                                                     expected_cohorts=PRIMARY, false_alerts_per_day=budget)
                    candidate = result["candidates"][0]
                    self.assertEqual(candidate["exposure_ns"], 256 * 1440 * MINUTE + shift)
                    self.assertEqual(candidate["false_per_day"], budget)
                    self.assertIs(candidate["feasible"], shift >= 0)
                    self.assertIs(result["disabled"], shift < 0)
