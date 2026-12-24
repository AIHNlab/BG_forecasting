"""Synthetic participant-cluster comparisons against explicit resampling."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import unittest

import numpy as np

from trainers.alarm_reporting import alarm_report
from trainers.native_events import evaluate_events, MINUTE


def visit(alarms=(), event=True, n=42):
    y = np.full(n, 100.)
    if event:
        y[6:9] = 60.
    p = np.zeros(n)
    p[list(alarms)] = 1.
    return evaluate_events(np.arange(n)*5*MINUTE, y, p, direction="low", threshold=.5)


def example():
    a, b = {}, {}
    for person, name, event, first, second in [
            ("private-1", "visit-1", True, [0, 20, 40], [2]),
            ("private-1", "visit-2", True, [], [0]),
            ("private-2", "visit-1", True, [3], []),
            ("private-3", "visit-1", False, [1], [2, 12]),
            ("private-4", "visit-1", False, [], [])]:
        key = ("X", person, name)
        a[key], b[key] = visit(first, event), visit(second, event)
    return a, b


def explicit(matrix, indices):
    # columns: eligible events, matches, scored alarms, minutes
    selected = matrix[indices]
    pos = selected[selected[:, 0] > 0]
    _, hits, scored, minutes = selected.sum(axis=0)
    return [np.mean(pos[:, 1]/pos[:, 0]) if len(pos) else np.nan,
            hits/scored if scored else np.nan,
            (scored-hits)*1440/minutes, scored*1440/minutes]


class AlarmReportingTests(unittest.TestCase):
    def test_absolute_intervals_share_participant_draws(self):
        a, b = example()
        result = alarm_report(a, b, expected_cohorts={"X"}, seed=19, draws=601)["cohorts"]["X"]
        weights = np.random.default_rng(19).multinomial(4, [.25]*4, size=601)
        for side, mapping in (("a", a), ("b", b)):
            per_person = [[] for _ in range(4)]
            for key, record in mapping.items():
                per_person[int(key[1][-1])-1].append(record)
            # Explicitly duplicate all of a participant's visits, including
            # those with no warnings, and recompute each denominator.
            rates, times = [], []
            for draw in weights:
                rows = [r for i, n in enumerate(draw) for _ in range(n) for r in per_person[i]]
                n = sum(len(r.eligible_onsets) for r in rows)
                if n:
                    rates.append(sum(len(r.matches) for r in rows)/n)
                leads = [t for r in rows for t in r.lead_minutes]
                if leads:
                    times.append(np.median(leads))
            for metric, sample in (("pooled_sensitivity", rates), ("median_lead_minutes", times)):
                value = result["intervals"][side][metric]
                self.assertEqual(value["defined_draws"], len(sample))
                if value["support"] >= 2:
                    np.testing.assert_allclose(value["ci95"], np.percentile(sample, [2.5, 97.5]))
                else:
                    self.assertIsNone(value["ci95"])
            self.assertEqual(result["intervals"][side]["pooled_sensitivity"]["support"], 2)
            self.assertEqual(result["intervals"][side]["median_lead_minutes"]["support"],
                             2 if side == "a" else 1)

    def test_singleton_unsupported_and_per_arm_differences(self):
        a, _ = example()
        b = {key: visit([], key[1] in ("private-1", "private-2")) for key in a}
        result = alarm_report(a, b, expected_cohorts={"X"}, draws=350)["cohorts"]["X"]
        self.assertIsNotNone(result["intervals"]["a"]["pooled_precision"]["ci95"])
        for name in ("pooled_precision", "median_lead_minutes"):
            self.assertEqual(result["intervals"]["b"][name]["support"], 0)
            self.assertEqual(result["intervals"]["b"][name]["defined_draws"], 0)
            self.assertIsNone(result["intervals"]["b"][name]["ci95"])
        self.assertIsNone(result["paired"]["pooled_precision"]["ci95"])
        self.assertNotIn("median_lead_minutes", result["paired"])
        self.assertAlmostEqual(result["paired"]["pooled_sensitivity"]["difference"], 2/3)

    def test_pool_visits_and_censoring(self):
        a, b = example()
        result = alarm_report(a, b, expected_cohorts={"X"})
        self.assertEqual(result["draws"], 10000)
        report = result["cohorts"]["X"]
        x = report["a"]
        self.assertEqual([x[k] for k in ("people", "visits", "people_with_events",
                                         "eligible_onsets", "issued", "scored_alarms",
                                         "matched", "false_alarms", "censored_alarms")],
                         [4, 5, 2, 3, 5, 4, 2, 2, 1])
        self.assertEqual(x["median_lead_minutes"], 22.5)
        self.assertEqual(x["pooled_sensitivity"], 2/3)
        self.assertEqual(x["pooled_precision"], .5)
        self.assertEqual(x["participant_sensitivity"], .75)
        self.assertEqual(report["paired"]["participant_sensitivity"]["difference"], .25)
        self.assertAlmostEqual(x["warnings_per_day"], 4*1440/655)
        self.assertAlmostEqual(x["false_per_day"], 2*1440/655)
        self.assertEqual(x["censored_slots"], 70)

    def test_reference_bootstrap_with_empty_denominators(self):
        a, b = example()
        actual = alarm_report(a, b, expected_cohorts={"X"}, seed=19, draws=601)
        paired = actual["cohorts"]["X"]["paired"]
        left = np.array([[2, 1, 2, 250], [1, 1, 1, 125], [0, 0, 1, 140], [0, 0, 0, 140]])
        right = np.array([[2, 2, 2, 250], [1, 0, 0, 125], [0, 0, 2, 140], [0, 0, 0, 140]])
        weights = np.random.default_rng(19).multinomial(4, [.25]*4, size=601)
        samples = []
        for row in weights:
            idx = np.repeat(np.arange(4), row)
            samples.append(np.subtract(explicit(left, idx), explicit(right, idx)))
        for key, values in zip(("participant_sensitivity", "pooled_precision",
                                "false_per_day", "warnings_per_day"), np.asarray(samples).T):
            defined = values[np.isfinite(values)]
            self.assertEqual(paired[key]["defined_draws"], len(defined))
            np.testing.assert_allclose(paired[key]["ci95"], np.percentile(defined, [2.5, 97.5]),
                                       atol=1e-12)
            self.assertTrue(paired[key]["sparse"])

    def test_support_per_arm_no_outcome_filter(self):
        a, b = example()
        b = {key: visit([0] if key[1] == "private-1" else [], key[1] in ("private-1", "private-2"))
             for key in b}
        pair = alarm_report(a, b, expected_cohorts={"X"})["cohorts"]["X"]["paired"]
        self.assertEqual(pair["pooled_precision"]["support_b"], 1)
        self.assertIsNone(pair["pooled_precision"]["ci95"])
        self.assertIsNotNone(pair["pooled_precision"]["difference"])
        self.assertIsNotNone(pair["warnings_per_day"]["ci95"])
        self.assertEqual(pair["warnings_per_day"]["support_a"], 4)
        self.assertIsNotNone(pair["participant_sensitivity"]["ci95"])

    def test_empty_exposure_no_events_and_singletons(self):
        short = visit([0], False, 6)
        rows = {("X", "private", "v"): short, ("Y", "private", "v"): visit([], False)}
        result = alarm_report(rows, rows, expected_cohorts={"Y", "X"}, draws=20)["cohorts"]
        self.assertEqual(result["X"]["a"]["issued"], 1)
        self.assertIsNone(result["X"]["a"]["median_lead_minutes"])
        self.assertIsNone(result["X"]["a"]["warnings_per_day"])
        self.assertIsNone(result["Y"]["a"]["pooled_sensitivity"])
        self.assertEqual(result["Y"]["a"]["false_per_day"], 0.)
        for r in result["X"]["paired"].values():
            self.assertIsNone(r["difference"])
            self.assertEqual(r["defined_draws"], 0)
        for r in result["Y"]["paired"].values():
            self.assertIsNone(r["ci95"])
        self.assertEqual(result["Y"]["paired"]["false_per_day"]["defined_draws"], 20)

    def test_reject_misalignment(self):
        a, b = example()
        key = next(iter(b))
        for field, value in dict(episodes=(), eligible_onsets=(7,), exposure_ns=1, exposed_slots=1,
                                 opportunities=1, cadence_minutes=15, segments=0, left_censored=1).items():
            with self.assertRaises(ValueError):
                alarm_report(a, {**b, key: replace(b[key], **{field: value})}, expected_cohorts={"X"})
        for wrong in ([], list(b.items())[1:], list(b.items()) + list(b.items())):
            with self.assertRaises(ValueError):
                alarm_report(a, wrong, expected_cohorts={"X"})
        for opts in (dict(draws=True), dict(seed=-1), dict(draws=1), dict(expected_cohorts={"Y"})):
            with self.assertRaises(ValueError):
                alarm_report(a, b, **{"expected_cohorts": {"X"}, **opts})

    def test_private_repeatable_by_cohort(self):
        a, b = example()
        log = StringIO()
        with redirect_stderr(log), redirect_stdout(log):
            first = alarm_report(a, b, expected_cohorts={"X"})
            other = alarm_report(reversed(list(a.items())), b, expected_cohorts={"X"})
        self.assertEqual(first, other)
        self.assertEqual(log.getvalue(), "")
        for token in ("private-", "visit-"):
            self.assertNotIn(token, json.dumps(first, allow_nan=False))

    def test_unequal_exposure_and_complete_support(self):
        a, b = {}, {}
        for i in range(10):
            for n in (24, 55):
                key = ("X", str(i), str(n))
                a[key], b[key] = visit([0], n=n), visit([6], n=n)
        result = alarm_report(a, b, expected_cohorts={"X"}, draws=200)["cohorts"]["X"]
        self.assertAlmostEqual(result["a"]["eligible_person_days"], 10*(8+38)*5/1440)
        self.assertAlmostEqual(result["b"]["false_per_day"], 2*1440/(46*5))
        self.assertAlmostEqual(result["paired"]["false_per_day"]["difference"], -2*1440/(46*5))
        for row in result["paired"].values():
            self.assertFalse(row["sparse"])
            self.assertEqual(row["defined_draws"], 200)
            self.assertIsNotNone(row["ci95"])

    def test_no_scored_alarms_one_side(self):
        a = {("X", str(i), "v"): visit([0]) for i in range(3)}
        b = {k: visit([]) for k in a}
        result = alarm_report(a, b, expected_cohorts={"X"}, draws=20)["cohorts"]["X"]
        precision = result["paired"]["pooled_precision"]
        self.assertIsNone(precision["difference"])
        self.assertEqual(precision["defined_draws"], 0)
        self.assertEqual(result["paired"]["participant_sensitivity"]["ci95"], [1., 1.])
        self.assertEqual(result["b"]["warnings_per_day"], 0.)
