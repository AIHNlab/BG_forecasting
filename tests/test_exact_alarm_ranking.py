"""Synthetic rational ties, differences smaller than a float ULP and budget edges."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from trainers import event_sweep, validation_threshold
from trainers.alarm_policy import PolicyBinding, freeze_policy, load_policy
from trainers.native_events import MINUTE
from trainers.validation_predictions import PRIMARY, ValidationOutput, calibrate
from trainers.validation_threshold import Visit


def visit(name, person, y, p, shift=0):
    t = np.arange(len(y), dtype=np.int64) * 5 * MINUTE
    t[1:] += shift
    return Visit("validation", name, str(person), "v", t, y, p, 5)


def population(rows):
    for name in sorted(PRIMARY - {"Ohio"}):
        rows.append(visit(name, 0, np.full(24, 110.), np.full(24, np.nan)))
    return ValidationOutput({}, [], {("head", "low"): [("type1", r) for r in rows]}, None)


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
    def verify(self, output, budget, winner, wrong):
        rows = [r for _, r in output.visits["head", "low"]]
        result = calibrate(output, "low", budget=budget)
        self.assertEqual(result["selected"]["threshold"], winner)
        for module in (validation_threshold, event_sweep):
            reduced = module.select_threshold(rows, thresholds=[.50, .80], direction="low",
                                              expected_cohorts=PRIMARY, false_alerts_per_day=budget)
            self.assertEqual(reduced["selected"], result["selected"])
        with TemporaryDirectory() as root:
            path = Path(root) / "policy"
            binding = PolicyBinding("a"*64, "b"*64, "c"*64, "d"*64, 1, "low", budget)
            pin = freeze_policy(path, output, binding=binding, evidence=result)
            self.assertEqual(load_policy(path, expected_sha256=pin, binding=binding).cutoff, winner)
            doc = json.loads(path.read_bytes())
            for case in ("wrong_winner", "bad_ratio", "budget", "legacy"):
                corrupted = deepcopy(doc)
                evidence = corrupted["evidence"]
                if case == "wrong_winner":
                    evidence["selected"] = evidence["candidates"][wrong]
                elif case == "bad_ratio":
                    evidence["candidates"][50]["sensitivity_ratio"] = [1, 0]
                elif case == "budget":
                    candidate = evidence["candidates"][50]
                    candidate["feasible"] = not candidate["feasible"]
                else:
                    corrupted["schema"] = "validation-head-5min-v1"
                raw = (json.dumps(corrupted, sort_keys=True, separators=(",", ":")) + "\n").encode()
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    load_policy(path, expected_sha256=sha256(raw).hexdigest(), binding=binding)
        return result

    def test_true_tie(self):
        output = episodes([5, 5], [1, -1], 140)
        # Add two hits shared across both thresholds for the second person.
        p = output.visits["head", "low"][1][1].scores
        p[[152, 292]] = .80
        for budget in (.25, .5, 1.):
            result = self.verify(output, budget, .80, 50)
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
                output = population([visit("Ohio", 0, y, p, shift)])
                rows = [r for _, r in output.visits["head", "low"]]
                if budget == .5 and shift == -1:
                    # All probabilities above .80 miss the event. At .80 the
                    # rounded rate equals the budget, but it is infeasible.
                    binding = PolicyBinding("a"*64, "b"*64, "c"*64, "d"*64, 1, "low", budget)
                    with TemporaryDirectory() as root:
                        path = Path(root) / "policy"
                        pin = freeze_policy(path, output, binding=binding)
                        policy = load_policy(path, expected_sha256=pin, binding=binding)
                        self.assertEqual(policy.reason, "no_detections")
                        doc = json.loads(path.read_bytes())
                        doc["evidence"]["candidates"][80]["feasible"] = True
                        raw = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
                        path.write_bytes(raw)
                        with self.assertRaises(ValueError):
                            load_policy(path, expected_sha256=sha256(raw).hexdigest(), binding=binding)
                for module in (validation_threshold, event_sweep):
                    result = module.select_threshold(rows, thresholds=[.80], direction="low",
                                                     expected_cohorts=PRIMARY, false_alerts_per_day=budget)
                    candidate = result["candidates"][0]
                    self.assertEqual(candidate["exposure_ns"], 256 * 1440 * MINUTE + shift)
                    self.assertEqual(candidate["false_per_day"], budget)
                    self.assertIs(candidate["feasible"], shift >= 0)
                    self.assertIs(result["disabled"], shift < 0)
