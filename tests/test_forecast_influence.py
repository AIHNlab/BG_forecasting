"""Synthetic fixed predictions and paired sufficient statistics only."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from test_forecast_family import fixture
import test_verified_forecasts as locked
from trainers import forecast_influence as influence
from trainers import paired_rmse
from trainers.forecast_family import COMPARATORS, SETTINGS


TRANSFER = SETTINGS[-1][1]


def unbalanced(first=((9, 9, 9), (-3, -3, -3), (None, -6, None)), second=(0, -2)):
    # Same person labels recur in different cohorts. Windows vary by two orders
    # of magnitude and the third person contributes only to the middle horizon.
    models = {k: [r for r in v if r.cohort not in TRANSFER] for k, v in fixture().items()}
    groups = (first, [(v,) * 3 for v in second], [(0,) * 3] * 2)
    for name, group in zip(TRANSFER, groups):
        for i, vector in enumerate(group):
            n = 10**i
            for h, delta in zip(paired_rmse.HORIZONS, vector):
                if delta is not None:
                    for arm, rows in models.items():
                        error = max(0, delta if arm == "primary" else -delta)
                        rows.append(paired_rmse.ParticipantStats(
                            name, f"private-{i}", h, n * error**2, n, f"origin-secret-{i}-{h}"))
    return models


def transfer(models):
    return influence.forecast_influence(**models)["contrasts"][-1]


class InfluenceTests(unittest.TestCase):
    def test_equal_weight_and_unequal_support(self):
        models = unbalanced()
        c = transfer(models)
        # Cohort means: (3 + 0 + 3)/3, -1, 0. The extra person affects just 60 min.
        self.assertEqual(c["full_mean"], 1/3)
        self.assertEqual(c["leave_one_cohort_out"], dict(
            omissions=3, defined=3, undefined=0, minimum=-.5, maximum=1.,
            sign_reversals=1, exact_zeros=0))
        self.assertEqual(c["leave_one_participant_out"], dict(
            omissions=7, defined=7, undefined=0, minimum=-1.5, maximum=11/6,
            sign_reversals=1, exact_zeros=1))
        models["primary"], models["global_linear"] = models["global_linear"], models["primary"]
        reverse = transfer(models)
        self.assertEqual(reverse["full_mean"], -1/3)
        for key in ("leave_one_cohort_out", "leave_one_participant_out"):
            self.assertEqual(reverse[key]["sign_reversals"], 1)

    def test_direct_recalculation_all_contrasts(self):
        models = unbalanced()
        report = influence.forecast_influence(**models)
        self.assertEqual(report["family_size"], 9)
        self.assertEqual([(r["setting"], r["comparator"]) for r in report["contrasts"]],
                         [(s, m) for s, _ in SETTINGS for m in COMPARATORS])
        for row in report["contrasts"]:
            cohorts = dict(SETTINGS)[row["setting"]]

            def recalculate(names, omitted=None):
                def retain(arm):
                    return [r for r in models[arm] if r.cohort in names
                            and (r.cohort, r.participant) != omitted]
                result = paired_rmse.compare(retain("primary"), retain(row["comparator"]),
                                             expected_cohorts=names, draws=2)
                return result["macro"]["mean"]["difference"]

            def check(key, estimates):
                summary = row[key]
                self.assertEqual(summary["defined"], len(estimates))
                self.assertAlmostEqual(summary["minimum"], min(estimates))
                self.assertAlmostEqual(summary["maximum"], max(estimates))
                self.assertEqual(summary["sign_reversals"], sum(x * full < 0 for x in estimates))
                self.assertEqual(summary["exact_zeros"], estimates.count(0))

            full = recalculate(cohorts)
            self.assertAlmostEqual(row["full_mean"], full)
            check("leave_one_cohort_out", [recalculate(set(cohorts) - {c}) for c in cohorts])
            if row["setting"] == "holdout":
                people = {(r.cohort, r.participant) for r in models["primary"]
                          if r.cohort in cohorts}
                check("leave_one_participant_out", [recalculate(cohorts, p) for p in people])
            else:
                self.assertNotIn("leave_one_participant_out", row)

    def test_undefined_omissions_preserve_required_cells(self):
        models = unbalanced(first=((9, 9, 9), (None, 3, None)))
        detail = transfer(models)["leave_one_participant_out"]
        self.assertEqual((detail["defined"], detail["undefined"]), (5, 1))
        one = {k: [r for r in rows if r.participant == "private-0"] for k, rows in models.items()}
        result = transfer(one)
        self.assertEqual(result["leave_one_cohort_out"]["defined"], 3)
        self.assertEqual(result["leave_one_participant_out"], dict(
            omissions=3, defined=0, undefined=3, minimum=None, maximum=None,
            sign_reversals=0, exact_zeros=0))

    def test_exact_cancellation_and_strict_reversal(self):
        tied = transfer(unbalanced(second=(-2, -2)))
        self.assertEqual(tied["full_mean"], 0.)
        for key in ("leave_one_cohort_out", "leave_one_participant_out"):
            self.assertLess(tied[key]["minimum"], 0.)
            self.assertGreater(tied[key]["maximum"], 0.)
            self.assertEqual(tied[key]["sign_reversals"], 0)
        # Summing binary64 deltas naively can erase the unit difference here.
        first = [(v,) * 3 for v in (2**54, 1, -2**54)]
        c = transfer(unbalanced(first, second=(0, 0)))
        self.assertEqual(c["full_mean"], 1/9)
        self.assertEqual(c["leave_one_cohort_out"]["exact_zeros"], 1)
        self.assertEqual(c["leave_one_participant_out"]["exact_zeros"], 1)
        self.assertEqual(c["leave_one_participant_out"]["sign_reversals"], 1)

    def test_fixed_support_and_integrity_before_summarizing(self):
        models = fixture()
        rows = models["global_linear"]
        last = rows[-1]
        with patch.object(influence, "_contrast") as calculate:
            for bad in (rows[:-1], rows + [last], rows[:-1] + [replace(last, count=37)],
                        rows[:-1] + [replace(last, origin_fingerprint="other")],
                        rows[:-1] + [replace(last, squared_error_sum=float("nan"))],
                        rows[:-1] + [replace(last, squared_error_sum=-1)]):
                with self.assertRaises(ValueError):
                    influence.forecast_influence(**dict(models, global_linear=bad))
            with self.assertRaises(ValueError):
                influence.forecast_influence(**{
                    k: [r for r in v if r.cohort != TRANSFER[-1] or r.minutes != 60]
                    for k, v in models.items()})
            calculate.assert_not_called()

    def test_order_and_aggregate_only(self):
        models = unbalanced()
        out = influence.forecast_influence(**models)
        reverse = {k: reversed(v) for k, v in models.items()}
        self.assertEqual(out, influence.forecast_influence(**reverse))
        payload = json.dumps(out, allow_nan=False)
        for token in ("private-", "origin-secret", "fingerprint", "p_holm", "ci95"):
            self.assertNotIn(token, payload)

    def test_verified_wrapper_checks_identity_and_retains_inference(self):
        case = locked.LockedForecastTests
        case.setUpClass()
        args = dict(test=case.data["test"], holdout=case.data["holdout"], purpose="outer_frozen",
                    design=case.design, expected_design_sha256=case.design.digest(),
                    prediction_pins=case.receipts)
        report = influence.verified_forecasts_with_influence(**args)
        extra = report.pop("influence")
        self.assertEqual(report, case().call())
        for c, standard in zip(extra["contrasts"], report["family"]["contrasts"]):
            self.assertAlmostEqual(c["full_mean"], standard["macro"]["mean"]["difference"])
        pop = args["holdout"]
        point = pop.points["primary"]
        changed = replace(point, participants=pop.points["matched"].participants)
        wrong = replace(pop, points={**pop.points, "primary": changed})
        with patch.object(influence, "forecast_influence") as calculate:
            for edit in (dict(holdout=wrong), dict(expected_design_sha256="9"*64),
                         dict(purpose="validation_frozen")):
                with self.assertRaises(ValueError):
                    influence.verified_forecasts_with_influence(**(args | edit))
            calculate.assert_not_called()
