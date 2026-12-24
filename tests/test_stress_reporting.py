"""Generated outer rows and private synthetic forecasts only."""
from dataclasses import replace
import json
import unittest

import numpy as np

from trainers.outer_stress import PairedErrors, StressResult
from trainers.stress_reporting import _subset, stress_report
from trainers.paired_rmse import HORIZONS
import test_verified_forecasts as fixtures


def synthetic(pop, scenario, affected):
    primary = pop.points["primary"]
    rows = pop.rows
    empty = PairedErrors(0, 0., 0.)
    all_rows = {(s.cohort, s.record.person, h): empty for s in rows.data.series for h in HORIZONS}
    changed = dict(all_rows)
    n = sum(len(s.origins) for s in rows.data.series if s.cohort in affected)
    for r in primary.participants:
        key = r.cohort, r.participant, r.minutes
        original = r.squared_error_sum
        if r.cohort in affected:
            changed[key] = all_rows[key] = PairedErrors(r.count, original, 4*original)
        else:
            all_rows[key] = PairedErrors(r.count, original, original)
    result = StressResult(rows.partition, scenario, primary.prediction_sha256, len(rows), n,
                          all_rows, changed)
    return result, dict(rows=rows, primary=primary, partition=rows.partition,
                        scenario=scenario, expected_prediction_sha256=primary.prediction_sha256)


class StressReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.LockedForecastTests.setUpClass()
        cls.data = fixtures.LockedForecastTests.data

    def test_union_and_no_support(self):
        result, kw = synthetic(self.data["test"], "no_events", {"Ohio", "T1DEXI"})
        out = stress_report(result, **kw)
        self.assertNotIn("private-", json.dumps(out, allow_nan=False))
        self.assertEqual(set(out["settings"]), {"temporal", "participant"})
        temporal = out["settings"]["temporal"]
        self.assertEqual(temporal["population"]["Ohio"]["people"], 3)
        self.assertEqual(temporal["all_eligible"]["cohorts"]["Ohio"]["people"], [2, 1, 1])
        self.assertEqual(temporal["all_eligible"]["macro"]["mean"]["difference"], 1/3)
        self.assertIsNone(temporal["all_eligible"]["macro"]["mean"]["ci95"])
        self.assertTrue(temporal["all_eligible"]["macro"]["mean"]["small_sample"])
        participant = out["settings"]["participant"]
        self.assertEqual(participant["required_cohorts"], ["Shanghai_T2DM", "T1DEXI"])
        self.assertGreater(participant["all_eligible"]["cohorts"]["AI4Food"]["targets"][0], 0)
        self.assertEqual(participant["all_eligible"]["macro"]["mean"]["difference"], .5)
        for setting in (participant, temporal):
            missing = setting["changed_only"]["macro"]["30"]
            self.assertIsNone(missing["difference"])
            self.assertEqual(missing["valid_draws"], 0)

        result, kw = synthetic(self.data["holdout"], "no_meals", set())
        holdout = stress_report(result, **kw)["settings"]["holdout"]
        self.assertEqual(holdout["required_cohorts"], [])
        self.assertEqual(len(holdout["population"]), 3)
        self.assertIsNone(holdout["all_eligible"]["macro"]["mean"]["difference"])
        self.assertIsNone(holdout["changed_only"]["macro"]["mean"]["difference"])

    def test_outage_and_meal_support(self):
        pop = self.data["holdout"]
        result, kw = synthetic(pop, "cgm_outage_30", pop.rows.cohorts)
        h = stress_report(result, **kw)["settings"]["holdout"]
        self.assertEqual(h["all_eligible"], h["changed_only"])
        self.assertEqual(h["all_eligible"]["macro"]["mean"]["difference"], 1.)
        result, kw = synthetic(self.data["test"], "meal_delay_60", {"T1DEXI"})
        out = stress_report(result, **kw)["settings"]
        self.assertEqual(out["temporal"]["required_cohorts"], ["Ohio", "Tidepool_SAP100"])
        self.assertEqual(out["participant"]["required_cohorts"], ["T1DEXI"])

    def test_resampling_reference(self):
        # The two missing horizons belong to different people. Preserve the
        # whole participant across all three columns and both arms.
        matrices = {"a": np.array([[1., 4., 0.], [3., np.nan, 2.], [np.nan, 5., 1.]]),
                    "b": np.array([[4., 2., -1.], [2., 1., 2.]])}
        table, groups = {}, {}
        rng = np.random.default_rng(42)
        draws = np.zeros((10000, 3))
        for name, matrix in matrices.items():
            n = len(matrix)
            groups[name] = list(range(n))
            for i, row in enumerate(matrix):
                for h, value in zip(HORIZONS, row):
                    k = 100 if i == 0 else 1
                    table[name, i, h] = (PairedErrors(k, 4.*k, (2+value)**2*k)
                                         if np.isfinite(value) else PairedErrors(0, 0., 0.))
            # Expand multinomial counts into explicit participant indices.
            weights = rng.multinomial(n, [1/n]*n, size=10000)
            sampled = np.repeat(np.tile(np.arange(n), 10000), weights.ravel()).reshape(-1, n)
            values = matrix[sampled]
            with np.errstate(invalid="ignore"):
                draws += np.nansum(values, axis=1) / np.isfinite(values).sum(axis=1) / 2
        report = _subset(table, groups, set(groups))
        self.assertEqual(report["cohorts"]["a"]["targets"], [101, 101, 102])
        self.assertEqual(report["macro"]["30"]["difference"], 2.5)
        for key, values in zip(("30", "60", "120", "mean"), (*draws.T, draws.mean(axis=1))):
            cell = report["macro"][key]
            self.assertEqual(cell["valid_draws"], np.isfinite(values).sum())
            np.testing.assert_allclose(cell["ci95"], np.nanpercentile(values, [2.5, 97.5]))
        self.assertLess(report["macro"]["mean"]["valid_draws"], report["macro"]["30"]["valid_draws"])

    def test_real_accumulation_partial_changes(self):
        from torch.utils.data import DataLoader
        from trainers.outer_stress import _add, _report
        pop = self.data["test"]
        result, kw = synthetic(pop, "cgm_outage_60", set())
        predictions = kw["primary"].predictions
        totals, cursor, changed = {}, 0, 0
        for batch in DataLoader(pop.rows, batch_size=17):
            n = len(batch["origin"])
            mask = np.arange(cursor, cursor+n) % 3 == 1
            original = predictions[cursor:cursor+n]
            disturbed = original.copy()
            disturbed[mask] -= 1.
            _add(totals, batch, original, disturbed, mask)
            cursor += n
            changed += int(mask.sum())
        result = replace(result, all_rows=_report(totals, 0), changed_rows=_report(totals, 1),
                         changed_origins=changed)
        out = stress_report(result, **kw)["settings"]["participant"]
        self.assertEqual(out["changed_only"]["macro"]["mean"]["difference"], -1.)
        self.assertTrue(-1. < out["all_eligible"]["macro"]["mean"]["difference"] < 0.)
        self.assertEqual(out["changed_only"]["macro"]["30"]["targets"],
                         out["changed_only"]["full_population"]["targets"][0])

    def test_reject_inconsistent_results(self):
        result, kw = synthetic(self.data["test"], "no_meals", {"Ohio"})
        key = next(k for k, v in result.changed_rows.items() if v.count)
        for bad in (replace(result, scenario="no_bolus"), replace(result, partition="holdout"),
                    replace(result, prediction_sha256="0"*64), replace(result, changed_origins=0),
                    replace(result, all_rows={k:v for k,v in result.all_rows.items() if k != key}),
                    replace(result, changed_rows=result.changed_rows | {key: PairedErrors(1, 1., np.nan)}),
                    replace(result, all_rows=result.all_rows | {key: PairedErrors(1, 0., 0.)})):
            with self.assertRaises(ValueError):
                stress_report(bad, **kw)
        result, kw = synthetic(self.data["test"], "no_meals", {"AI4Food"})
        with self.assertRaises(ValueError):
            stress_report(result, **kw)
