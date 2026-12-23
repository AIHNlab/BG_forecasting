"""Synthetic CPU-only stress tests at fixed validation origins."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, STEP, TrainingStats, Windows
from trainers.validation_perturbations import SCENARIOS, validation_view


MIN = STEP // 5
BASE = pd.Timestamp("2022-01-01", tz="UTC")


def frame(cadence=5):
    t = pd.date_range(BASE, periods=121, freq=f"{cadence}min")
    return pd.DataFrame(dict(timestamp=t, available_at=t, cbg=100. + np.arange(len(t)),
                             bolus=1., carbInput=10., bolus_gap=False, carbInput_gap=False))


def windows(df, cadence=5, visit="one", role="validation"):
    dataset = "AI4Food" if cadence == 15 else "Ohio2018"
    r = Recording(dataset, "synthetic", visit, Path(), Clinical(dataset, "type1"))
    s = Series(r, role, df, Settings(steps=48))
    stats = TrainingStats.from_state(dict(mean=[100., 1., 10.], scale=[10., 1., 5.],
                                          count=[100, 10, 10], tokens=[]))
    return Windows([s], stats)


def at(view, minute):
    t = BASE.value + minute * MIN
    i = view.series[0].origins.searchsorted(t)
    sample = view[i]
    assert sample["origin"] == t
    return sample


class PerturbationTests(unittest.TestCase):
    def test_all_views_keep_population_and_source_unchanged(self):
        for cadence in (5, 15):
            data = windows(frame(cadence), cadence)
            original = at(data, 240)
            s = data.series[0]
            saved = {k: tuple(a.copy() for a in v) for k, v in s.events.items()}
            for scenario in SCENARIOS:
                view = validation_view(data, scenario)
                self.assertFalse(view.augment)
                self.assertIs(view.stats, data.stats)
                self.assertIs(view.series[0].origins, s.origins)
                self.assertIs(view.series[0].record, s.record)
                self.assertEqual(len(view), len(data))
                sample = at(view, 240)
                for field in ("metadata", "cohort", "person", "visit", "origin", "future", "offsets"):
                    np.testing.assert_equal(sample[field], original[field])
                self.assertFalse(sample["masked"].any())
            for k, v in original.items():
                np.testing.assert_equal(at(data, 240)[k], v)
            for k, arrays in saved.items():
                for actual, expected in zip(s.events[k], arrays):
                    np.testing.assert_array_equal(actual, expected)

    def test_outage_removes_endpoints_before_interpolation(self):
        for cadence in (5, 15):
            for minutes in (30, 60):
                data = windows(frame(cadence), cadence)
                sample = at(validation_view(data, f"cgm_outage_{minutes}"), 240)
                base = at(data, 240)
                # In 15-minute data the two slots interpolated up to the first
                # removed endpoint must disappear too.
                n = minutes // 5 + cadence // 5 - 1
                self.assertTrue((sample["x"][-1-n:-1, 0] == -9).all())
                self.assertFalse(sample["observed"][-1-n:-1, 0].any())
                self.assertFalse(sample["interpolated"][-1-n:-1].any())
                self.assertTrue(sample["observed"][-1, 0])
                np.testing.assert_array_equal(sample["x"][-1], base["x"][-1])
                np.testing.assert_array_equal(sample["x"][:-1-n], base["x"][:-1-n])
                for name in ("x", "observed", "target"):
                    np.testing.assert_array_equal(sample[name][:, 1:], base[name][:, 1:])

    def test_jitter_uses_actual_time_not_slot(self):
        for cadence in (5, 15):
            for shift in (-1, 1):
                df = frame(cadence)
                df.loc[210 // cadence, ["timestamp", "available_at"]] += pd.Timedelta(minutes=shift)
                data = windows(df, cadence)
                sample = at(validation_view(data, "cgm_outage_30"), 240)
                self.assertEqual(sample["observed"][-7, 0], shift < 0)
                self.assertTrue(sample["observed"][-1, 0])
                self.assertTrue((sample["x"][-6:-1, 0] == -9).all())
                if cadence == 15:
                    self.assertEqual(sample["interpolated"][-8], shift < 0)

    def test_outage_rematches_unaffected_boundary_candidate(self):
        for cadence in (5, 15):
            df = frame(cadence)
            earlier = BASE + pd.Timedelta(minutes=209)
            df.loc[len(df)] = [earlier, earlier, 175., np.nan, np.nan, False, False]
            data = windows(df, cadence)
            view = validation_view(data, "cgm_outage_30")
            self.assertNotEqual(at(data, 240)["x"][-7, 0], 7.5)
            self.assertEqual(at(view, 240)["x"][-7, 0], 7.5)

    def test_delay_adds_to_availability_and_keeps_occurrence(self):
        for cadence in (5, 15):
            df = frame(cadence)
            df["carbInput"] = np.nan
            df.loc[len(df)] = [BASE + pd.Timedelta(minutes=150), BASE + pd.Timedelta(minutes=180),
                               np.nan, np.nan, 20., False, False]
            data = windows(df, cadence)
            for delay in (30, 60):
                view = validation_view(data, f"meal_delay_{delay}")
                self.assertFalse(at(view, 180 + delay - cadence)["observed"][:, 2].any())
                sample = at(view, 180 + delay)
                self.assertEqual(sample["observed"][:, 2].sum(), 1)
                self.assertEqual(sample["x"][-1-(30+delay)//5, 2], 2.)

    def test_thinning_is_per_timestamp_record_and_seed(self):
        df = frame()
        df = pd.concat([df, df.assign(bolus=2., cbg=np.nan, carbInput=np.nan)], ignore_index=True)
        data = windows(df)
        shuffled = windows(df.sample(frac=1, random_state=7))
        for scenario in ("bolus_thin_25", "bolus_thin_50"):
            def retained(source, seed=7):
                s = validation_view(source, scenario, seed=seed).series[0]
                t, counts = np.unique(s.events["bolus"][0], return_counts=True)
                self.assertTrue((counts == 2).all())
                self.assertTrue(0 < len(t) < 121)
                return t
            original = retained(data)
            if scenario == "bolus_thin_25":
                kept_at_25 = set(original)
            else:
                self.assertLess(set(original), kept_at_25)
            np.testing.assert_array_equal(original, retained(shuffled))
            self.assertFalse(np.array_equal(original, retained(data, seed=8)))
            self.assertFalse(np.array_equal(original, retained(windows(df, visit="two"))))
            view = validation_view(data, scenario, seed=7)
            early, late = at(view, 240), at(view, 245)
            np.testing.assert_array_equal(early["x"][1:, 1], late["x"][:-1, 1])
            self.assertEqual(set(early["x"][:, 1]), {-9., 2.})

    def test_early_events_padding_and_gap_preservation(self):
        df = frame()
        df.loc[25, ["bolus_gap", "carbInput_gap"]] = True
        df.loc[len(df)] = [BASE - pd.Timedelta(minutes=30), BASE + pd.Timedelta(minutes=100),
                           np.nan, np.nan, 25., False, False]
        data = windows(df)
        self.assertEqual(at(data, 120)["padding"].sum(), 17)
        delayed = validation_view(data, "meal_delay_30")
        self.assertEqual(at(delayed, 120)["padding"].sum(), 23)
        self.assertEqual(at(delayed, 130)["padding"].sum(), 15)
        self.assertEqual(at(validation_view(data, "no_events"), 120)["padding"].sum(), 23)
        for scenario in SCENARIOS:
            sample = at(validation_view(data, scenario), 240)
            self.assertFalse(sample["observed"][-24, 1:].any())
        for scenario, missing in (("no_bolus", [1]), ("no_meals", [2]), ("no_events", [1, 2])):
            sample = at(validation_view(data, scenario), 240)
            self.assertTrue((sample["x"][:, missing] == -9).all())
            self.assertFalse(sample["observed"][:, missing].any())

    def test_thinned_early_bolus_changes_padding_only_when_available(self):
        df = frame()
        df.loc[len(df)] = [BASE - pd.Timedelta(minutes=30), BASE + pd.Timedelta(minutes=125),
                           np.nan, 3., np.nan, False, False]
        data = windows(df)
        decisions = set()
        for seed in range(20):
            view = validation_view(data, "bolus_thin_50", seed=seed)
            retained = view.series[0].events["bolus"][0][0] < BASE.value
            decisions.add(bool(retained))
            self.assertEqual(at(view, 120)["padding"].sum(), 23)
            self.assertEqual(at(view, 125)["padding"].sum(), 16 if retained else 22)
        self.assertEqual(decisions, {True, False})
        self.assertEqual(at(data, 125)["padding"].sum(), 16)

    def test_guards(self):
        data = windows(frame())
        for invalid in (windows(frame(), role="test"), windows(frame(), role="train"),
                        Windows(data.series, data.stats, withhold=["bolus"]),
                        validation_view(data, "no_events")):
            with self.assertRaises(ValueError):
                validation_view(invalid, "no_bolus")
        for name in ("meal_delay_15", "cgm_outage_90", "bolus_thin_100"):
            with self.assertRaises(ValueError):
                validation_view(data, name)
        data.series[0].record = replace(data.series[0].record, dataset="Shanghai_T1DM")
        with self.assertRaises(ValueError):
            validation_view(data, "no_events")
