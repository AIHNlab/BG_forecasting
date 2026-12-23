"""Synthetic, already visit-pooled participant statistics."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from trainers import paired_rmse as rmse


DESIGN = dict(expected_cohorts=["y", "x"], draws=517, seed=19)


def fixture():
    # A sparse cohort, unequal cohort sizes and unequal window counts.
    groups = {"x": [(1, 4, 2), (3, None, 4), (5, 2, None)],
              "y": [(8, 1, 9), (6, 3, 7)]}
    rows = []
    for name, people in groups.items():
        for i, values in enumerate(people):
            for h, value in zip(rmse.HORIZONS, values):
                if value is not None:
                    n = (i + 1) ** 3
                    rows.append(rmse.ParticipantStats(name, f"private-{i}", h, n*value**2, n,
                                                      f"fingerprint-{i}-{h}"))
    return rows


class AbsoluteTests(unittest.TestCase):
    def test_equal_weighting_and_explicit_resampling(self):
        rows = fixture()
        report = rmse.absolute(iter(rows), **DESIGN)
        self.assertEqual(report, rmse.absolute(reversed(rows), **DESIGN))
        x = report["cohorts"]["x"]
        self.assertEqual(x["people"], [3, 2, 2])
        self.assertEqual(x["windows"], [36, 28, 9])
        self.assertEqual(x["mean"]["rmse"], 3.)
        macro = report["macro"]
        self.assertEqual([macro[h]["rmse"] for h in ("30", "60", "120")], [5., 2.5, 5.5])
        self.assertAlmostEqual(macro["mean"]["rmse"], 13/3)
        self.assertLess(macro["mean"]["valid_draws"], DESIGN["draws"])
        # Independent explicit participant replication, including undefined
        # cells and a final partial block of bootstrap draws.
        rng = np.random.default_rng(DESIGN["seed"])
        draws = []
        for values in ([[1, 4, 2], [3, np.nan, 4], [5, 2, np.nan]], [[8, 1, 9], [6, 3, 7]]):
            n = len(values)
            weights = rng.multinomial(n, np.full(n, 1/n), size=DESIGN["draws"])
            cohort = []
            for w in weights:
                columns = np.repeat(values, w, axis=0).T
                cohort.append([np.nanmean(c) if np.isfinite(c).any() else np.nan for c in columns])
            draws.append(np.asarray(cohort))
        for section, samples in ((x, draws[0]), (macro, np.mean(draws, axis=0))):
            for key, column in zip(("30", "60", "120", "mean"), (*samples.T, samples.mean(1))):
                valid = column[np.isfinite(column)]
                self.assertEqual(section[key]["valid_draws"], len(valid))
                np.testing.assert_allclose(section[key]["ci95"], np.percentile(valid, [2.5, 97.5]))

    def test_draw_alignment_with_paired_deltas(self):
        a = fixture()
        b = [replace(r, squared_error_sum=r.count*(i % 5)**2) for i, r in enumerate(a)]
        samples = []
        resample = rmse._resample

        def capture(*args):
            block = resample(*args)
            samples.append(block)
            return block

        with patch.object(rmse, "_resample", side_effect=capture):
            rmse.absolute(a, **DESIGN)
            rmse.absolute(b[::-1], **DESIGN)
            rmse.compare(a, b, **DESIGN)
        self.assertEqual(len(samples), 6)
        for left, right, delta in zip(samples[:2], samples[2:4], samples[4:]):
            np.testing.assert_allclose(left-right, delta, equal_nan=True, atol=1e-14)

    def test_sparse_and_unsupported_no_reweighting(self):
        rows = fixture()
        rows = [r for r in rows if r.cohort != "x" or r.minutes == 120
                or (r.minutes == 60 and r.participant == "private-0")]
        result = rmse.absolute(rows, **DESIGN)
        for section in (result["cohorts"]["x"], result["macro"]):
            for key in ("30", "mean"):
                self.assertIsNone(section[key]["rmse"])
                self.assertIsNone(section[key]["ci95"])
                self.assertEqual(section[key]["valid_draws"], 0)
                self.assertEqual(section[key]["min_people"], 0)
            self.assertIsNone(section["60"]["ci95"])
            self.assertEqual(section["60"]["min_people"], 1)
            self.assertTrue(section["60"]["small_sample"])
            self.assertIsNotNone(section["120"]["ci95"])
        self.assertEqual(result["macro"]["60"]["rmse"], 3.)
        self.assertIsNotNone(result["cohorts"]["y"]["mean"]["ci95"])
        text = json.dumps(result, allow_nan=False)
        self.assertNotIn("private-", text)
        self.assertNotIn("fingerprint-", text)
        with self.assertRaises(ValueError):
            rmse.compare(rows, rows, **DESIGN)
        for invalid in (rows + rows[:1], [r for r in rows if r.cohort == "y"], []):
            with self.assertRaises(ValueError):
                rmse.absolute(invalid, **DESIGN)
