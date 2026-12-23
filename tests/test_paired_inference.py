"""Synthetic CPU comparisons, no training or inference on recordings."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
import unittest

import numpy as np

from trainers.paired_inference import ENDPOINTS, holm_family, sign_flip
from trainers.paired_rmse import HORIZONS, ParticipantStats, compare


def fixture(groups):
    a, b = [], []
    for name, people in groups.items():
        for i, changes in enumerate(people):
            for h, d in zip(HORIZONS, changes):
                if d is None:
                    continue
                n = 1 + i * 9
                row = ParticipantStats(name, f"private-{i:03}", h, n*(10+d)**2, n, "fingerprint")
                a.append(row)
                b.append(replace(row, squared_error_sum=n*100))
    return a, b


def brute(groups, signs):
    # Independent reconstruction: average within cohort after flipping the
    # original differences. The same sign is reused for every observed horizon.
    signs = iter(signs)
    cohorts = []
    for people in groups.values():
        values = [[], [], []]
        for person in people:
            sign = next(signs)
            for xs, delta in zip(values, person):
                if delta is not None:
                    xs.append(int(sign)*delta)
        cohorts.append([Fraction(sum(xs), len(xs)) for xs in values])
    points = [sum(col)/len(groups) for col in zip(*cohorts)]
    return points + [sum(points)/3]


class InferenceTests(unittest.TestCase):
    def test_exact_sparse_unequal_cohorts_and_joint_signs(self):
        groups = {"A": [(1, 2, 4), (2, -3, 1), (None, 3, -2)],
                  "B": [(3, 1, -1), (-2, 2, 0)]}
        a, b = fixture(groups)
        r = sign_flip(a, b, expected_cohorts=groups)
        self.assertEqual((r["method"], r["draws"], r["participants"]), ("exact", 32, 5))
        reference = compare(a, b, expected_cohorts=groups, draws=32)["macro"]
        observed = brute(groups, [1]*5)
        exact = [brute(groups, bits) for bits in product((-1, 1), repeat=5)]
        for i, key in enumerate(ENDPOINTS):
            row = r["endpoints"][key]
            hits = sum(abs(v[i]) >= abs(observed[i]) for v in exact)
            self.assertEqual(row["p"], hits/32)
            self.assertEqual(row["extreme"], hits)
            self.assertAlmostEqual(row["difference"], reference[key]["difference"])
            self.assertIsNone(row["mc_se"])
        self.assertEqual(r, sign_flip(a[::-1], b, expected_cohorts=groups, seed=17))
        self.assertNotIn("private-", json.dumps(r, allow_nan=False))

    def test_cancellation_and_exact_limit(self):
        a, b = fixture({"A": [(1, -1, 0)]*16})
        r = sign_flip(a, b, expected_cohorts={"A"})
        self.assertEqual(r["method"], "exact")
        self.assertEqual(r["endpoints"]["30"]["p"], 2/65536)
        for endpoint in ("mean", "120"):
            self.assertEqual(r["endpoints"][endpoint]["p"], 1.)

    def test_mc_replay_plus_one_ties_and_joint_draws(self):
        groups = {"A": [(1, i%3-1, i%4-2) for i in range(17)]}
        a, b = fixture(groups)
        kw = dict(expected_cohorts=groups, draws=1031, seed=37)
        actual = sign_flip(a, b, **kw)
        self.assertEqual(actual["method"], "monte_carlo")
        self.assertEqual(actual, sign_flip(a[::-1], b[::-1], **kw))
        rng = np.random.Generator(np.random.PCG64(37))
        samples = rng.integers(0, 2, size=(1031, 17), dtype=np.int8)*2-1
        observed = brute(groups, [1]*17)
        simulated = [brute(groups, s) for s in samples]
        for i, key in enumerate(ENDPOINTS):
            hits = sum(abs(v[i]) >= abs(observed[i]) for v in simulated)
            row = actual["endpoints"][key]
            self.assertEqual(row["extreme"], hits)
            self.assertEqual(row["p"], (hits+1)/1032)
            self.assertLessEqual(row["mc_se"], actual["mc_se_bound"])
        self.assertEqual(actual["endpoints"]["30"]["p"], actual["mc_resolution"])
        self.assertGreater(actual["mc_se_bound"], 0.)

    def test_singleton_suppresses_every_endpoint(self):
        a, b = fixture({"A": [(1, 1, None), (2, 2, 2)]})
        r = sign_flip(a, b, expected_cohorts={"A"})
        self.assertEqual((r["method"], r["draws"]), ("singleton", 0))
        for row in r["endpoints"].values():
            self.assertIsNone(row["p"])
            self.assertIsNone(row["extreme"])

    def test_checks_match_compare_and_reject_seed_stacking(self):
        a, b = fixture({"A": [(1, 2, 3)]*3})
        for x, y in [(a, b[:-1]), (a+a, b+b), ([], []),
                     ([r for r in a if r.minutes != 30], [r for r in b if r.minutes != 30]),
                     (a, [replace(b[0], count=100)] + b[1:]),
                     (a, [replace(b[0], origin_fingerprint="other")] + b[1:])]:
            for fn in (sign_flip, compare):
                with self.assertRaises(ValueError):
                    fn(x, y, expected_cohorts={"A"})
        with self.assertRaises(ValueError):
            sign_flip(a, b, expected_cohorts={"A", "B"})
        for kw in (dict(seed=True), dict(seed=-1), dict(draws=0), dict(draws=4.5)):
            with self.assertRaises(ValueError):
                sign_flip(a, b, expected_cohorts={"A"}, **kw)

    def test_family_unavailable_retains_slot_and_no_unplanned_endpoints(self):
        pairs = {"first": fixture({"A": [(1, 1, 1)]*6}),
                 "second": fixture({"A": [(1, 1, 1)]})}
        plan = [("first", "mean"), ("second", "30")]
        family = holm_family(pairs, planned=plan, expected_cohorts={"A"})
        self.assertEqual(family["family_size"], 2)
        first, second = family["tests"]
        self.assertEqual(first["p"], 2/64)
        self.assertEqual(first["p_holm"], 4/64)
        self.assertIsNone(second["p_holm"])
        for bad in ([], plan[:1], plan*2, plan + [("first", "unknown")],
                    plan + [("extra", "mean")]):
            with self.assertRaises(ValueError):
                holm_family(pairs, planned=bad, expected_cohorts={"A"})
