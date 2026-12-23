"""Coverage denominators and event gaps are descriptive only."""
import unittest

import numpy as np
import pandas as pd

from cohort_inventory import _cohort, _visit


def frame(minutes, glucose, zone=None):
    times = pd.Timestamp("2024-02-01", tz=zone) + pd.to_timedelta(minutes, unit="min")
    return pd.DataFrame(dict(timestamp=times, cbg=glucose, bolus=np.nan, carbInput=np.nan))


class CoverageTests(unittest.TestCase):
    def test_gaps_and_conflicts(self):
        rows = frame([0, 5, 5, 10, 10, 15, 31, 36], [100, 99, 99, 80, 81, 85, 87, 84])
        v = _visit(rows, 5)
        self.assertEqual((v["duplicates"], v["conflicts"], v["count"]), (1, 1, 5))
        np.testing.assert_array_equal(v["missing"], [1, 2])
        c = _cohort([("a", v)], 5)
        self.assertEqual(c["pooled_missing_fraction"], 3/8)
        self.assertEqual(c["gap_minutes"]["median"], 7.5)
        self.assertIsNone(c["recorded_events"]["bolus"]["between_hours"])

    def test_separate_periods_and_people(self):
        a = _visit(frame([0, 15, 30], [80, 79, 78]), 15)
        b = _visit(frame([1440, 1455], [80, 79]), 15)
        c = _cohort([("a", b), ("a", a), ("b", b)], 15)
        self.assertEqual((c["people"], c["visits"], c["overlapping_people"]), (2, 3, 0))
        self.assertIsNone(c["gap_minutes"])
        self.assertEqual(c["elapsed_days"]["mean"], 30/1440)
        self.assertAlmostEqual(c["calendar_span_days"]["mean"], (1455+15)/2880)
        self.assertEqual(c["nominal_reading_days"]["mean"], 7*15/2880)
        self.assertEqual(_cohort([("a", a), ("a", a)], 15)["overlapping_people"], 1)

    def test_recorded_times_and_delay(self):
        df = frame([-5, 0, 0, 10, 15, 30, 35], [np.nan, 90, np.nan, np.nan, 110, 115, np.nan], "UTC")
        df["bolus"] = [1, 1, 2, 0, 3, 4, 5]
        df["available_at"] = df.timestamp
        df.loc[5,"available_at"] += pd.Timedelta(minutes=10)
        row = _cohort([("a", _visit(df, 15))], 15)["recorded_events"]["bolus"]
        self.assertEqual(row["times"], 2)
        self.assertEqual(row["between_hours"]["median"], .25)
