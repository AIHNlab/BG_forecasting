"""Synthetic recordings only."""
import unittest
from io import StringIO
from unittest.mock import patch

import pandas as pd

from data.history import history
from dataloaders.native_sources import read_native


class NativeTests(unittest.TestCase):
    def test_ohio_completion_and_coincident_events(self):
        xml = """<patient>
          <glucose_level><event ts="03-04-2020 12:02:01" value="101"/></glucose_level>
          <meal><event carbs="30" ts="03-04-2020 12:02:01"/></meal>
          <bolus><event ts_begin="03-04-2020 11:58:30" dose="2"
                        ts_end="03-04-2020 12:22:30"/></bolus>
        </patient>"""
        for name in ("Ohio2018", "Ohio2020"):
            df = read_native(name, StringIO(xml))
            self.assertEqual(df.timestamp.iloc[0], pd.Timestamp("2020-04-03 11:58:30"))
            self.assertEqual(df.timestamp.iloc[1], df.timestamp.iloc[2])
            self.assertEqual(df.carbInput.dropna().tolist(), [30])
            self.assertEqual(df.cbg.dropna().tolist(), [101])
            self.assertEqual(df.bolus.dropna().tolist(), [2])
            self.assertEqual(df.available_at.iloc[0], pd.Timestamp("2020-04-03 12:22:30"))
            self.assertFalse(df.loc[df.available_at <= df.timestamp.iloc[1], "bolus"].notna().any())

    def test_tidepool_units_scope_and_delayed_component(self):
        csv = """time,type,value,units,normal,carbInput,extended,duration
2020-01-01T09:01:02.123Z,cbg,5,mmol/L,,,,
2020-01-01T09:02:00Z,bolus,,,1,,2,600000
2020-01-01T09:03:00Z,wizard,,,5,20,,
2020-01-01T09:04:00Z,smbg,111,mg/dL,,,,
2020-01-01T09:05:00Z,cbg,120,mg/dL,,,,
"""
        for name in ("Tidepool_SAP100", "Tidepool_HCL150"):
            df = read_native(name, StringIO(csv))
            self.assertEqual(df.cbg.dropna().tolist(), [90, 120])
            self.assertEqual(df.timestamp.iloc[0], pd.Timestamp("2020-01-01T09:01:02.123Z"))
            self.assertEqual(df.bolus.dropna().tolist(), [1, 2])
            self.assertEqual(df.available_at.iloc[2], pd.Timestamp("2020-01-01T09:12:00Z"))
            self.assertEqual(df.carbInput.dropna().tolist(), [20] if "SAP" in name else [])
        with self.assertRaises(ValueError):
            read_native("Tidepool_SAP100", StringIO(csv.replace("600000", "")))

    def test_extended_boluses_across_fall_back(self):
        csv = """time,type,value,normal,extended,duration,carbInput
2021-11-07T01:58:00-04:00,bolus,,1,2,600000,
2021-11-07T01:30:00-05:00,bolus,,3,4,600000,
2021-11-07T01:05:00-05:00,cbg,5,,,,
2021-11-07T01:08:00-05:00,cbg,6,,,,
"""
        for name in ("Tidepool_SAP100", "Tidepool_HCL150"):
            df = read_native(name, StringIO(csv))
            self.assertTrue(df.timestamp.is_monotonic_increasing)
            doses = df.loc[df.bolus.notna()]
            self.assertEqual(doses.bolus.tolist(), [1, 2, 3, 4])
            self.assertEqual(doses.available_at.tolist(), [
                pd.Timestamp("2021-11-07T" + time + ":00Z")
                for time in ("05:58", "06:08", "06:30", "06:40")])
            for time, total in (("06:05", 1), ("06:08", 3)):
                origin = pd.Timestamp("2021-11-07T" + time + ":00Z")
                self.assertEqual(history(df, origin, cadence=5, steps=4).bolus.sum(), total)

    def test_shanghai_native_gaps(self):
        raw = pd.DataFrame({"Date": ["2020-01-01 12:01", "2020-01-01 12:16"],
                            "CGM (mg / dl)": [100, 130], "CBG (mg / dl)": [80, 85],
                            "CSII - bolus insulin (IU)": ["-", 2]})
        for name in ("Shanghai_T1DM", "Shanghai_T2DM"):
            with patch.object(pd, "read_excel", return_value=raw):
                df = read_native(name, "synthetic.xlsx")
            self.assertEqual(df.cbg.tolist(), [100, 130])
            self.assertEqual(df.timestamp.dt.minute.tolist(), [1, 16])
            self.assertEqual(df.bolus.dropna().tolist(), [2])
            self.assertTrue(df.carbInput.isna().all())

    def test_sensor_only_shanghai(self):
        raw = pd.DataFrame({"Date": ["2020-01-01"], "CBG ": [80]})
        with patch.object(pd, "read_excel", return_value=raw):
            with self.assertRaises(ValueError):
                read_native("Shanghai_T2DM", "synthetic.xls")
            raw["CGM "] = 110
            self.assertEqual(read_native("Shanghai_T2DM", "synthetic.xls").cbg.item(), 110)

    def test_t1dexi_sparse_events(self):
        df = read_native("T1DEXI", StringIO("""timestamp,cbg,bolus,carbInput
2020-01-01 12:00:01,101,0,-2
2020-01-01 12:01:00,,2,15
2020-01-01 12:02:00,,0,0
"""))
        self.assertEqual(len(df), 2)
        self.assertTrue(pd.isna(df.cbg.iloc[1]))
        self.assertEqual(df.bolus.dropna().tolist(), [2])
        self.assertEqual(df.carbInput.dropna().tolist(), [15])

    def test_t1dexi_uses_explicit_availability(self):
        csv = """timestamp,cbg,bolus,carbInput,available_at
2020-01-01 08:03:00,,2,20,2020-01-01 08:09:00
2020-01-01 08:05:00,100,,,2020-01-01 08:05:00
2020-01-01 08:10:00,105,,,2020-01-01 08:10:00
"""
        df = read_native("T1DEXI", StringIO(csv))
        before = history(df, df.timestamp.iloc[1], cadence=5, steps=3)
        after = history(df, df.timestamp.iloc[2], cadence=5, steps=3)
        self.assertTrue(before[["bolus", "carbInput"]].isna().all().all())
        self.assertEqual(after[["bolus", "carbInput"]].sum().tolist(), [2, 20])
        for value in ("", "invalid"):
            with self.assertRaises(ValueError):
                read_native("T1DEXI", StringIO(csv.replace("2020-01-01 08:09:00", value)))
        missing = csv.replace("carbInput", "unexpected")
        with self.assertRaises(ValueError):
            read_native("T1DEXI", StringIO(missing))

    def test_ai4food_no_rounding(self):
        csv = "timestamp,glucose_value_in_mg_dl\n2020-01-01 12:02:15+01:00,107"
        df = read_native("AI4Food", StringIO(csv))
        self.assertEqual(df.timestamp.iloc[0], pd.Timestamp("2020-01-01 12:02:15+01:00"))
        self.assertEqual(df.cbg.tolist(), [107])

    def test_glucobench_scope_and_recording_boundary(self):
        csv = "id,time,gl,bolus\na,2020-01-01 12:02:01,99,2\n"
        for cohort in ("Broll", "Colas", "Hall", "Dubosson", "Weinstock"):
            df = read_native("Glucobench_" + cohort, StringIO(csv))
            self.assertEqual(df.cbg.tolist(), [99])
            self.assertTrue(df[["bolus", "carbInput"]].isna().all().all())
        with self.assertRaises(ValueError):
            read_native("Glucobench_Hall", StringIO(csv + "b,2020-01-01 12:03:00,102,1\n"))
