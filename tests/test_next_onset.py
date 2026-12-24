"""CPU-generated visits and independent synthetic frozen policies."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings
from trainers.native_events import MINUTE
from trainers.native_run import input_digest
from trainers.next_onset import next_onset_report, next_onset_support
from trainers.outer_alarms import score_outer_alarms
from trainers.outer_forecasts import _OuterRows
import test_outer_alarms as fixtures
from test_alarm_support import data


def generated(times, abnormal, direction="low", slow=False, names=None):
    role = "holdout" if slow else "test"
    parts = []
    for name in names or (["Shanghai_T1DM"] if slow else ["Ohio2018"]):
        r = Recording(name, "synthetic-person", "test" if slow else "testing", Path(),
                      Clinical(name, "type1"))
        y = np.where(np.isin(times, abnormal), 60. if direction == "low" else 190., 100.)
        frame = pd.DataFrame(dict(timestamp=pd.to_datetime(times, unit="m"), cbg=y))
        parts.append(Series(r, role, frame, Settings()))
    windows = data(parts)
    return _OuterRows(windows, partition=role, settings=windows.cfg,
                      expected_cohorts={s.cohort for s in parts},
                      expected_visits=[s.record.key for s in parts])


def example(stop=1535, direction="low", names=None):
    return generated(np.arange(-115, stop+1, 5), [35, 40, 45, 65, 70, 75], direction, names=names)


class NextOnsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.policies = {(d, off): fixtures.policy(Path(temp.name), d, off)
                        for d in ("low", "high") for off in (False, True)}

    def score(self, rows, alerts=(0, 30), direction="low", disabled=False, **flags):
        origins = np.concatenate([s.origins for s in rows.data.series])
        fire = np.isin(origins, np.asarray(alerts) * MINUTE)
        forecasts = np.full((len(rows), 24), 100., dtype="f")
        forecasts[fire] = 60. if direction == "low" else 190.
        arrays = dict(**fixtures.MODEL, forecasts=forecasts, low=fire.astype(float), high=fire.astype(float))
        signed = fixtures.signed(rows, arrays, self.policies[direction, disabled])
        result = score_outer_alarms(rows, **signed, **flags)
        args = dict(partition=rows.partition, expected_cohorts=rows.cohorts, **flags)
        for k in ("cadence", "direction", "groups", "expected_prediction_sha256", "expected_policy_sha256"):
            args[k] = signed[k]
        return result, args

    def report(self, rows, **kw):
        results, args = self.score(rows, **kw)
        before = repr(results)
        report = next_onset_report(rows, results, **args)
        self.assertEqual(before, repr(results))
        self.assertNotIn("synthetic-person", json.dumps(report, allow_nan=False))
        support = next_onset_support(rows, expected_inputs=input_digest(rows.data),
                                    **{k: v for k, v in args.items() if not k.endswith("sha256")})
        counts = support["support"]["pooled"]
        self.assertNotIn("next_hits", counts)
        self.assertNotIn("lead", json.dumps(support))
        for arm, visits in results.items():
            row = report[arm]["pooled"]
            self.assertEqual({k: row[k] for k in counts}, counts)
            self.assertEqual(row["exposure_ns"], sum(r.exposure_ns for r in visits.values()))
            self.assertEqual(row["scored_alarms"], sum(len(r.scored) for r in visits.values()))
            self.assertEqual(row["issued"], sum(len(r.issued) for r in visits.values()))
            self.assertEqual(row["locked_hits"], sum(len(r.matches) for r in visits.values()))
        return report

    def test_repeat_and_support_cutoff(self):
        for end, eligible in ((1535, 2), (100, 1)):
            for direction in ("low", "high"):
                report = self.report(example(end, direction), direction=direction)
                for arm in ("head", "forecast", "forecast_with_confirmation"):
                    r = report[arm]["pooled"]
                    self.assertEqual((r["locked_hits"], r["locked_eligible"]), (2, 2))
                    self.assertEqual((r["next_hits"], r["next_eligible"]), (1, eligible))
                    self.assertEqual((r["unmatched_repeats"], r["locked_spanning_onset"]), (1, 1))
                    self.assertEqual(r["eligibility_lost"], 2-eligible)
                    self.assertEqual(r["hits_lost_ineligible"], 2-eligible)
                    self.assertEqual(r["hits_lost_still_eligible"], eligible-1)
                    self.assertEqual(r["next_false_alarms"], 1)
                    self.assertEqual(r["scored_alarms"], 2)
                    self.assertEqual(r["next_false_per_day"], 1/r["eligible_person_days"])
                    self.assertEqual(r["warnings_per_day"], 2/r["eligible_person_days"])

    def test_confirmation_inclusive_and_origin_mask(self):
        # 35 is abnormal, 50/55 are pending recovery. 60 is confirmation.
        r = self.report(example(), alerts=(0, 5, 30, 35, 50, 55, 60, 65))["head"]["pooled"]
        self.assertEqual((r["issued"], r["refractory_suppressed"]), (3, 1))
        self.assertEqual((r["next_hits"], r["unmatched_repeats"]), (2, 1))
        self.assertEqual(r["hits_lost_still_eligible"], 0)
        self.assertEqual(r["locked_spanning_onset"], 1)

    def test_fifteen_minutes_and_exact_hour(self):
        for start, hits in ((60, 2), (75, 1)):
            rows = generated(np.arange(-105, 301, 15), [start, start+15, start+60, start+75],
                             direction="high", slow=True)
            r = self.report(rows, direction="high", alerts=(0, start+30, start+45))["head"]["pooled"]
            self.assertEqual(r["next_hits"], hits)
            self.assertEqual(r["next_eligible"], 2)
            self.assertEqual(r["issued"], 2)

    def test_gap_and_no_opportunity(self):
        rows = generated(np.r_[np.arange(-115, 46, 5), np.arange(75, 251, 5)], [80, 85, 90])
        r = self.report(rows)["head"]["pooled"]
        self.assertEqual((r["segments"], r["near_gap_onsets"], r["near_gap_next_eligible"]), (2, 1, 0))
        self.assertEqual((r["issued"], r["scored_alarms"], r["next_hits"]), (2, 0, 0))
        self.assertIsNone(r["warnings_per_day"])
        self.assertIsNone(r["next_participant_sensitivity"])

    def test_disabled_and_visits_pooled(self):
        report = self.report(example(names=["Ohio2018", "Ohio2020"]), disabled=True)
        r = report["head"]["cohorts"]["Ohio"]
        self.assertEqual((r["people"], r["visits"], r["next_eligible"]), (1, 2, 4))
        self.assertEqual((r["issued"], r["next_hits"], r["warnings_per_day"]), (0, 0, 0.))
        self.assertIsNone(r["next_pooled_precision"])
        self.assertEqual(report["forecast"]["pooled"]["next_hits"], 2)
        self.assertEqual(r["exposure_ns"], report["forecast"]["pooled"]["exposure_ns"])

    def test_eligibility_loss_without_warnings(self):
        r = self.report(example(100), disabled=True)["head"]["pooled"]
        self.assertEqual((r["locked_eligible"], r["next_eligible"], r["eligibility_lost"]), (2, 1, 1))
        self.assertEqual((r["next_hits"], r["hits_lost_ineligible"], r["issued"]), (0, 0, 0))
        self.assertEqual(r["exposed_slots"], 7)

    def test_segment_reset_and_left_censoring(self):
        # A gap cuts the prior episode before recovery. Starting the next
        # segment abnormal is left-censored, followed by a new eligible event.
        rows = generated(np.r_[np.arange(-115, 51, 5), np.arange(80, 351, 5)],
                         [40, 45, 50, 80, 85, 90, 230, 235, 240])
        r = self.report(rows, alerts=(0, 200))["head"]["pooled"]
        self.assertEqual((r["left_censored"], r["confirmed_onsets"]), (1, 2))
        self.assertEqual((r["next_eligible"], r["next_hits"], r["censored_alarms"]), (1, 1, 1))

    def test_four_readings_and_strict_break(self):
        r = self.report(example(), sensitivity=True)["head"]["pooled"]
        self.assertEqual((r["confirmed_onsets"], r["next_eligible"]), (0, 0))
        times = np.arange(-115, 301, 5)
        times[times >= 25] += 1
        rows = generated(times, [31, 36, 41])
        self.assertEqual(self.report(rows)["head"]["pooled"]["next_hits"], 1)
        strict = self.report(rows, strict=True)["head"]["pooled"]
        self.assertEqual((strict["segments"], strict["near_gap_onsets"], strict["next_hits"]), (2, 1, 0))

    def test_hit_pooling_across_visits_and_cohorts(self):
        times = np.arange(-115, 1536, 5)
        parts = [example().data.series[0],
                 generated(times, [10, 15, 20], names=["Ohio2020"]).data.series[0],
                 generated(times, [15, 20, 25], names=["T1DEXI"]).data.series[0]]
        # Two Ohio visits of the same person and a separate cohort.
        windows = data(parts)
        rows = _OuterRows(windows, partition="test", settings=windows.cfg,
                          expected_cohorts={"Ohio", "T1DEXI"},
                          expected_visits=[s.record.key for s in parts])
        report = self.report(rows, alerts=(0, 30, 60, 1500))
        for arm in ("head", "forecast", "forecast_with_confirmation"):
            block = report[arm]
            # Locked hits have leads [35, 35], [10], [15]. Next-onset
            # replaces the second 35 by 5. The late issues are censored.
            for summary, locked, nxt in ((block["pooled"], 25, 12.5),
                                         (block["cohorts"]["Ohio"], 35, 10),
                                         (block["cohorts"]["T1DEXI"], 15, 15)):
                self.assertEqual(summary["locked_median_lead_minutes"], locked)
                self.assertEqual(summary["next_median_lead_minutes"], nxt)
                self.assertEqual(summary["censored_alarms"], summary["visits"])
                self.assertEqual({k for k in summary if "lead" in k},
                                 {"locked_median_lead_minutes", "next_median_lead_minutes"})
                self.assertTrue(all(v is None or type(v) in (int, float) for v in summary.values()))
            self.assertEqual(block["pooled"]["locked_hits"], 4)
            self.assertEqual(block["pooled"]["next_hits"], 4)
            self.assertEqual(block["cohorts"]["Ohio"]["people"], 1)
        for token in ("Ohio2018", "Ohio2020", "testing", "synthetic-person", "times_ns"):
            self.assertNotIn(token, json.dumps(report))

    def test_elapsed_leads_with_jitter_and_no_hits(self):
        rows = example()
        s = rows.data.series[0]
        jitter = 17_123_456_789
        s.times[s.times == 35 * MINUTE] += jitter
        s.origins = s._origins()
        report = self.report(rows, alerts=(0, 30, 60, 1500), disabled=True)
        for section in ("pooled", "cohorts"):
            def summary(arm):
                part = report[arm][section]
                return part if section == "pooled" else part["Ohio"]
            for rule in ("locked", "next"):
                self.assertIsNone(summary("head")[rule + "_median_lead_minutes"])
            for arm in ("forecast", "forecast_with_confirmation"):
                r = summary(arm)
                self.assertEqual(r["locked_median_lead_minutes"], (70 * MINUTE + jitter) / (2 * MINUTE))
                self.assertEqual(r["next_median_lead_minutes"], (40 * MINUTE + jitter) / (2 * MINUTE))

    def test_reject_substitution_and_malformed(self):
        rows = example()
        results, args = self.score(rows)
        for change in (dict(direction="high"), dict(expected_policy_sha256="0"*64),
                       dict(expected_prediction_sha256="f"*64), dict(partition="holdout"),
                       dict(cadence=15), dict(expected_cohorts=set()), dict(strict=1)):
            with self.assertRaises(ValueError):
                next_onset_report(rows, results, **(args | change))
        key, event = next(iter(results["head"].items()))
        for bad in ({}, results | {"head": results["forecast"]},
                    results | {"head": {key: replace(event, matches=())}}):
            with self.assertRaises(ValueError):
                next_onset_report(rows, bad, **args)
        support = {k: v for k, v in args.items() if not k.endswith("sha256")}
        with self.assertRaises(ValueError):
            next_onset_support(rows, expected_inputs="0"*64, **support)
        rows.data.series[0].origins = rows.data.series[0].origins[1:]
        with self.assertRaises(ValueError):
            next_onset_support(rows, expected_inputs=input_digest(rows.data), **support)


if __name__ == "__main__":
    unittest.main()
