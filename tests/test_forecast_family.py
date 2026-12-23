"""Synthetic sufficient statistics only."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import unittest
from unittest.mock import patch

from trainers import paired_rmse
from trainers.forecast_family import forecast_family, SETTINGS


def fixture():
    rows = []
    for _, names in SETTINGS:
        for name in names:
            for i in range(2):
                for h in (30, 60, 120):
                    n = 10 if i else 1
                    rows.append(paired_rmse.ParticipantStats(
                        name, f"private-{i}", h, 100*n, n, f"origin-secret-{i}-{h}"))
    def offset(delta):
        return [replace(r, squared_error_sum=(10+delta)**2 * r.count) for r in rows]
    return dict(primary=rows, matched=offset(1), lstm=offset(-2), global_linear=offset(0))


def run(models):
    return forecast_family(**models, bootstrap_draws=64, sign_draws=127, seed=17)


class ForecastFamilyTests(unittest.TestCase):
    def test_fixed_plan_direction_and_single_correction(self):
        expected = {
            "temporal": {"Ohio", "Tidepool_HCL150", "Tidepool_SAP100"},
            "participant": {"T1DEXI", "AI4Food", "Glucobench_Colas", "Glucobench_Hall",
                            "Glucobench_Weinstock", "Shanghai_T2DM"},
            "holdout": {"Glucobench_Broll", "Glucobench_Dubosson", "Shanghai_T1DM"},
        }
        with patch.object(paired_rmse, "holm", wraps=paired_rmse.holm) as adjust:
            result = run(fixture())
            adjust.assert_called_once()
        self.assertEqual(result["family_size"], 9)
        rows = result["contrasts"]
        self.assertEqual([(c["setting"], c["comparator"]) for c in rows],
                         [(s, m) for s in expected for m in ("matched", "lstm", "global_linear")])
        for c in rows:
            self.assertEqual(set(c["cohorts"]), expected[c["setting"]])
            change = {"matched": -1, "lstm": 2, "global_linear": 0}[c["comparator"]]
            for detail in (c["macro"], *c["cohorts"].values()):
                for endpoint in ("30", "60", "120", "mean"):
                    self.assertEqual(detail[endpoint]["difference"], change)
                    self.assertEqual(detail[endpoint]["ci95"], [change, change])
                    self.assertNotIn("p", detail[endpoint])
            # With two people per cohort and constant nonzero effects only
            # all-positive and all-negative sign vectors are as extreme.
            test = c["mean_test"]
            if change == 0:
                self.assertEqual((test["p"], test["p_holm"]), (1., 1.))
            elif c["setting"] == "participant":
                self.assertEqual((test["p"], test["p_holm"]), (2/4096, 9*2/4096))
            else:
                self.assertEqual((test["p"], test["p_holm"]), (2/64, 7*2/64))

    def test_singleton_retains_all_slots(self):
        models = {k: [r for r in v if not (r.cohort == "Ohio" and r.minutes == 30
                                            and r.participant == "private-1")]
                  for k, v in fixture().items()}
        with patch.object(paired_rmse, "holm", wraps=paired_rmse.holm) as adjust:
            result = run(models)
        self.assertEqual(adjust.call_args.args[0][:3], [1., 1., 1.])
        self.assertEqual(len(result["contrasts"]), 9)
        for c in result["contrasts"][:3]:
            self.assertEqual(c["mean_test"]["method"], "singleton")
            self.assertIsNone(c["mean_test"]["p"])
            self.assertIsNone(c["mean_test"]["p_holm"])
            self.assertIsNone(c["macro"]["mean"]["ci95"])
            self.assertIsNotNone(c["macro"]["60"]["ci95"])
        self.assertEqual(result["contrasts"][3]["mean_test"]["p_holm"], 9*2/4096)

    def test_refuse_support_mismatch_before_any_analysis(self):
        models = fixture()
        last = models["global_linear"]
        invalid = [last[:-1], last + last[:1], []]
        for change in (dict(origin_fingerprint="other"), dict(count=12),
                       dict(participant="other"), dict(cohort="unknown")):
            invalid.append(last[:-1] + [replace(last[-1], **change)])
        with patch.object(paired_rmse, "compare") as compare:
            for rows in invalid:
                with self.assertRaises(ValueError):
                    run(dict(models, global_linear=rows))
            for keep in (lambda r: r.cohort != "Ohio",
                         lambda r: r.cohort != "Ohio" or r.minutes != 60):
                with self.assertRaises(ValueError):
                    run({k: list(filter(keep, v)) for k, v in models.items()})
            with self.assertRaises(TypeError):
                run({k: v for k, v in models.items() if k != "lstm"})
            compare.assert_not_called()

    def test_no_identifiers_and_row_order_invariance(self):
        models = fixture()
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            report = run(models)
            self.assertEqual(report, run({k: reversed(v) for k, v in models.items()}))
        self.assertEqual(stream.getvalue(), "")
        payload = json.dumps(report, allow_nan=False)
        for token in ("private-", "origin-secret", "fingerprint", "significant"):
            self.assertNotIn(token, payload)

    def test_monte_carlo_family(self):
        models = fixture()
        for rows in models.values():
            rows.extend([replace(r, participant="private-2") for r in rows
                         if r.participant == "private-1" and r.cohort in SETTINGS[1][1]])
        result = run(models)
        for c in result["contrasts"][3:6]:
            test = c["mean_test"]
            self.assertEqual(test["method"], "monte_carlo")
            self.assertEqual(test["draws"], 127)
            self.assertEqual(test["mc_resolution"], 1/128)
            self.assertGreaterEqual(test["p_holm"], test["p"])

    def test_equal_cohort_weights_despite_unequal_support(self):
        models = fixture()
        for name, rows in models.items():
            # One extra participant in Ohio only. Only that participant has
            # a nonzero 30-minute contrast against the global linear model.
            rows.extend([replace(r, participant="private-2",
                                 squared_error_sum=(16 if name == "global_linear"
                                                    and r.minutes == 30 else 10)**2 * r.count)
                         for r in rows if r.cohort == "Ohio" and r.participant == "private-1"])
        # Keep the remaining participants identical in this contrast.
        models["global_linear"][:-3] = models["primary"][:-3]
        result = run(models)["contrasts"][2]
        self.assertEqual(result["cohorts"]["Ohio"]["30"]["difference"], -2.)
        self.assertAlmostEqual(result["macro"]["30"]["difference"], -2/3)
        self.assertAlmostEqual(result["macro"]["mean"]["difference"], -2/9)
