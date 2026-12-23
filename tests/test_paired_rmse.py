"""Synthetic participant clusters only."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from io import StringIO
import json
import unittest

import numpy as np

from trainers.paired_rmse import ParticipantStats, compare, holm


def fixture():
    # Deliberately unequal origin counts, opposite horizon effects and
    # participant labels reused across cohorts.
    a, b = [], []
    for name, changes in (("x", (0, 2)), ("y", (3, 3, 3, 3))):
        for i, change in enumerate(changes):
            for h, delta in zip((30, 60, 120), (change, -change, 0)):
                n = 1 if i == 0 else 100
                row = ParticipantStats(name, f"private-{i}", h, n * (5 + delta)**2,
                                       n, f"fingerprint-{i}-{h}")
                a.append(row)
                b.append(replace(row, squared_error_sum=n * 25))
    return a, b


def paired(a, b, **kw):
    return compare(a, b, expected_cohorts=["x", "y"], draws=512, **kw)


class PairedTests(unittest.TestCase):
    def test_equal_weights_and_paired_horizon_draws(self):
        a, b = fixture()
        result = paired(a, b)
        x = result["cohorts"]["x"]
        self.assertEqual(x["30"]["difference"], 1.)
        self.assertEqual(x["windows"], [101] * 3)
        self.assertEqual(x["people"], [2] * 3)
        macro = result["macro"]
        self.assertEqual([macro[h]["difference"] for h in ("30", "60", "120")], [2, -2, 0])
        self.assertEqual(macro["30"]["ci95"], [1.5, 2.5])
        self.assertEqual(macro["mean"]["ci95"], [0, 0])
        self.assertTrue(macro["mean"]["small_sample"])
        self.assertEqual(macro["mean"]["valid_draws"], 512)

    def test_reproducibility_and_privacy(self):
        a, b = fixture()
        log = StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            result = paired(a, b, seed=123)
            self.assertEqual(result, paired(a[::-1], b[2:] + b[:2], seed=123))
            with self.assertRaises(ValueError) as bad:
                paired(a, b[:-1])
        self.assertEqual(log.getvalue(), "")
        for token in ("private-", "fingerprint-"):
            self.assertNotIn(token, json.dumps(result, allow_nan=False) + str(bad.exception))

    def test_singleton_and_sparse_support(self):
        a, b = fixture()
        result = paired(a[1:], b[1:])
        self.assertEqual(result["cohorts"]["x"]["people"], [1, 2, 2])
        self.assertIsNone(result["macro"]["30"]["ci95"])
        self.assertIsNone(result["macro"]["mean"]["ci95"])
        self.assertIsNotNone(result["macro"]["60"]["ci95"])
        self.assertIsNotNone(result["cohorts"]["y"]["30"]["ci95"])
        self.assertLess(result["macro"]["30"]["valid_draws"], 512)
        self.assertEqual(result["macro"]["30"]["difference"], 2.5)

    def test_fail_closed_alignment_and_support(self):
        a, b = fixture()
        for changes in (dict(origin_fingerprint="other"), dict(origin_fingerprint=""),
                        dict(participant="other"), dict(minutes=90), dict(count=5)):
            with self.assertRaises(ValueError):
                paired(a, [replace(b[0], **changes)] + b[1:])
        for subset in ([], a[6:], [r for r in a if r.cohort != "x" or r.minutes != 30],
                       a + a[:1]):
            with self.assertRaises(ValueError):
                paired(subset, subset)

    def test_invalid_rows_and_design(self):
        a, b = fixture()
        for field, bad in (("count", (0, -1, True, 1.5)),
                           ("squared_error_sum", (-1, np.inf, np.nan, True))):
            for value in bad:
                rows = [replace(a[0], **{field: value})] + a[1:]
                with self.assertRaises(ValueError):
                    paired(rows, rows)
        for kw in (dict(draws=0), dict(seed=-1), dict(seed=True), dict(draws=5.5)):
            with self.assertRaises(ValueError):
                compare(a, b, expected_cohorts={"x", "y"}, **kw)

    def test_reverse_contrast_and_paired_constant_difference(self):
        a, b = fixture()
        rows = [replace(r, squared_error_sum=r.count*(np.sqrt(r.squared_error_sum/r.count)+1)**2)
                for r in a]
        self.assertEqual(paired(a, rows)["macro"]["mean"]["ci95"], [-1., -1.])
        self.assertEqual(paired(rows, a)["macro"]["mean"]["ci95"], [1., 1.])

    def test_holm_original_order_monotonicity_ties_cap(self):
        np.testing.assert_allclose(holm([.04, .01, .03, .8]), [.09, .04, .09, .8])
        np.testing.assert_allclose(holm([.9, .02, .02, .9]), [1, .08, .08, 1])
        self.assertEqual(holm([]), [])
        self.assertEqual(holm([0, 1]), [0, 1])
        for bad in (-.1, 1.1, np.nan, np.inf, False, "0.5"):
            with self.assertRaises(ValueError):
                holm([bad])

    def test_explicit_resampling_reference(self):
        rng = np.random.default_rng(19)
        a, b = [], []
        # Compare the vectorized implementation with explicit row replication.
        samples = []
        for name, n in (("x", 12), ("y", 16)):
            changes = np.arange(n * 3).reshape(n, 3) % 7
            for i, row in enumerate(changes):
                for h, d in zip((30, 60, 120), row):
                    entry = ParticipantStats(name, f"k{i:02}", h, (1 + d)**2, 1, "synthetic")
                    a.append(entry)
                    b.append(replace(entry, squared_error_sum=1))
            weights = rng.multinomial(n, np.full(n, 1/n), size=512)
            samples.append([np.repeat(changes, w, axis=0).mean(axis=0) for w in weights])
        expected = np.mean(samples, axis=0)
        actual = paired(a, b, seed=19)["macro"]
        self.assertFalse(actual["mean"]["small_sample"])
        for i, key in enumerate(("30", "60", "120")):
            np.testing.assert_allclose(actual[key]["ci95"], np.percentile(expected[:, i], [2.5, 97.5]))
        np.testing.assert_allclose(actual["mean"]["ci95"], np.percentile(expected.mean(1), [2.5, 97.5]))
