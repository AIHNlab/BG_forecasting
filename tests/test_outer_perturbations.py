"""Synthetic CPU fixtures only."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_perturbations import perturbation_batches
from trainers.validation_perturbations import SCENARIOS, validation_view


BASE = pd.Timestamp("2022-01-01", tz="UTC")
CFG = Settings(steps=48)


def time_at(m):
    return BASE + pd.Timedelta(minutes=m)


def frame(step=5):
    t = pd.date_range(BASE, periods=270 // step + 1, freq=f"{step}min")
    return pd.DataFrame(dict(timestamp=t, available_at=t, cbg=100. + np.arange(len(t)),
                             bolus=1., carbInput=10., bolus_gap=False, carbInput_gap=False))


def windows(df, role, datasets):
    stats = TrainingStats.from_state(dict(mean=[100., 1., 10.], scale=[10., 1., 5.],
                                          count=[100, 10, 10], tokens=[]))
    records = [Recording(d, "synthetic", "testing", Path(), Clinical(d, "type1"))
               for d in datasets]
    return Windows([Series(r, role, df.copy(), CFG) for r in records], stats)


def outer(df, role="test", datasets=("Ohio2018",)):
    data = windows(df, role, datasets)
    return _OuterRows(data, partition=role, settings=CFG,
                      expected_cohorts={s.cohort for s in data.series},
                      expected_visits=[s.record.key for s in data.series])


def stream(rows, scenario, size=11):
    return perturbation_batches(rows, scenario, expected_inputs=input_digest(rows.data),
                                batch_size=size)


def at(rows, scenario, minute):
    for part in stream(rows, scenario):
        for i, origin in enumerate(part.batch["origin"]):
            if int(origin) == time_at(minute).value:
                return part.batch["x"][i], bool(part.changed[i])
    raise AssertionError("Missing synthetic origin")


class OuterPerturbationTests(unittest.TestCase):
    def test_all_scenarios_match_independent_validation_fixture(self):
        df = frame()
        df.loc[len(df)] = [time_at(95), time_at(110), np.nan, 2., 20., False, False]
        datasets = ("Ohio2018", "Ohio2020")
        rows = outer(df, datasets=datasets)
        reference = windows(df, "validation", datasets)
        pin = input_digest(rows.data)
        self.assertEqual(len(SCENARIOS), 9)
        for scenario in sorted(SCENARIOS):
            view = validation_view(reference, scenario)
            n = 0
            for part in stream(rows, scenario):
                self.assertEqual((part.partition, part.scenario), ("test", scenario))
                self.assertEqual(part.span, slice(n, min(n + 11, len(rows))))
                self.assertEqual(part.changed.dtype, torch.bool)
                b = part.batch
                for j in range(len(part.changed)):
                    original, expected = rows[n], view[n]
                    for key in ("dataset", "cohort", "person", "visit", "origin"):
                        self.assertEqual(b[key][j], original[key])
                    for key in ("future", "offsets"):
                        np.testing.assert_equal(b[key][j].numpy(), original[key])
                    for key in ("x", "observed", "masked", "padding", "interpolated"):
                        np.testing.assert_equal(b[key][j].numpy(), expected[key])
                    self.assertEqual(bool(part.changed[j]), bool((original["x"] != expected["x"]).any()))
                    n += 1
            self.assertEqual(n, len(rows))
            self.assertEqual(input_digest(rows.data), pin)

    def test_availability_same_slot_and_gap_precedence(self):
        df = frame()
        df["carbInput"] = np.nan
        for t in (146, 150):
            df.loc[len(df)] = [time_at(t), time_at(180), np.nan, np.nan, 10., False, False]
        rows = outer(df)
        for delay in (30, 60):
            scenario = f"meal_delay_{delay}"
            before, changed = at(rows, scenario, 175 + delay)
            self.assertTrue(changed and (before[:, 2] == -9).all())
            after, changed = at(rows, scenario, 180 + delay)
            self.assertFalse(changed)
            self.assertEqual(after[-1-(30+delay)//5, 2], 2.)
        df.loc[30, "carbInput_gap"] = True
        rows = outer(df)
        self.assertFalse(any(p.changed.any() for p in stream(rows, "no_meals")))

    def test_holdout_outage_rematching_and_interpolation(self):
        for shift in (-1, 0, 1):
            df = frame(15)
            if shift == 1:
                df.loc[14, ["timestamp", "available_at"]] = time_at(211)
            if shift == -1:
                df.loc[len(df)] = [time_at(209), time_at(209), 175., np.nan, np.nan, False, False]
            rows = outer(df, "holdout", ("Shanghai_T1DM",))
            x, changed = at(rows, "cgm_outage_30", 240)
            self.assertTrue(changed)
            self.assertEqual(x[-7, 0], 7.5 if shift < 0 else -9.)
            self.assertEqual(bool(x[-8, 0] != -9.), shift < 0)
            self.assertTrue((x[-6:-1, 0] == -9.).all())
            self.assertAlmostEqual(float(x[-1, 0]), 1.6)
            parts = list(stream(rows, "cgm_outage_60", 3))
            self.assertTrue(all(p.partition == "holdout" for p in parts))
            self.assertTrue(parts[-1].batch["future"][-1].isnan().all())

    def test_guards_before_first_batch(self):
        rows = outer(frame())
        pin = input_digest(rows.data)
        with self.assertRaises(ValueError):
            validation_view(rows.data, "no_events")
        for source, name, size in ((rows.data, "no_events", 1), (rows, "invalid", 1),
                                   (rows, "no_events", True), (rows, "no_events", 0)):
            with self.assertRaises(ValueError):
                next(perturbation_batches(source, name, expected_inputs=pin, batch_size=size))
        rows.data.series[0].events["bolus"][2][-1] += 1
        with self.assertRaises(ValueError):
            next(perturbation_batches(rows, "no_events", expected_inputs=pin))
        for attr, value in (("scenario", "no_events"), ("_chronos_support", True),
                            ("augment", True), ("withhold", [1]), ("partition", "validation")):
            rows = outer(frame())
            setattr(rows.data, attr, value)
            with self.assertRaises(ValueError):
                next(perturbation_batches(rows, "no_events", expected_inputs=pin))
