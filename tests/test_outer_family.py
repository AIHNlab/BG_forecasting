"""Private synthetic support parity and cross-partition substitution tests."""
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.partitions import HOLDOUT
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from pipeline.native_data import SOURCES
from trainers import outer_family as outer
from trainers.forecast_family import forecast_family
from trainers.origin_stats import ValidationRows, participant_stats
from trainers.outer_forecasts import _OuterRows, _participant_stats


CFG = Settings(steps=48)
OPTIONS = dict(bootstrap_draws=12, sign_draws=15, seed=19)


def series(name, partition, person, n):
    visit = "testing" if name.startswith("Ohio") else "test"
    r = Recording(name, person, visit, Path(), Clinical(name))
    times = pd.date_range("2022" if name == "Ohio2020" else "2020",
                          periods=n, freq=f"{r.cadence}min")
    df = pd.DataFrame(dict(timestamp=times, cbg=100. + np.arange(n)))
    if name == "Ohio2018" and n > 40:
        # At the first origin's +30 horizon the earlier inclusive edge wins.
        df.loc[29, "timestamp"] -= pd.Timedelta(seconds=120)
        df.loc[n] = [times[29] + pd.Timedelta(seconds=120), 400.]
        df.loc[40, "timestamp"] += pd.Timedelta(nanoseconds=1)
    return Series(r, partition, df, CFG)


def adapter(partition, reverse=False):
    group = [series(name, partition, "private-a", 64) for name in SOURCES
             if (name in HOLDOUT) == (partition == "holdout")]
    # Partial support for a second participant, and a visit with no targets.
    extra = "Ohio2020" if partition == "test" else "Glucobench_Broll"
    group.extend([series(extra, partition, "private-b", 33),
                  series(extra, partition, "private-c", 24)])
    stats = TrainingStats.from_state(dict(mean=[100., 1., 10.], scale=[10., 1., 2.],
                                          count=[120, 6, 4], tokens=["type1"]))
    data = Windows(group[::-1] if reverse else group, stats)
    return _OuterRows(data, partition=partition, settings=CFG,
                      expected_cohorts={s.cohort for s in group},
                      expected_visits=[s.record.key for s in group])


def pairs(rows):
    for batch in DataLoader(rows, batch_size=17):
        yield batch, torch.nan_to_num(batch["future"]) + 1.


def models(stats):
    return {name: [replace(s, squared_error_sum=s.count * error**2) for s in stats]
            for error, name in enumerate(("primary", "matched", "lstm", "global_linear"), 1)}


class OuterFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = {}
        for role in ("test", "holdout"):
            rows = adapter(role)
            cls.args["expected_" + role + "_sha256"] = outer.outer_support_pin(rows, partition=role)
            cls.args[role] = models(_participant_stats(rows, pairs(rows)))

    def reject(self, **changes):
        with patch.object(outer, "forecast_family") as aggregate:
            with self.assertRaises(ValueError):
                outer.outer_family(**(self.args | changes), **OPTIONS)
            aggregate.assert_not_called()

    def test_parity_canonical_order_and_no_inputs(self):
        for role in ("test", "holdout"):
            rows = adapter(role, reverse=True)
            with patch.object(_OuterRows, "__getitem__", side_effect=AssertionError), \
                    patch.object(Series, "inputs", side_effect=AssertionError), \
                    patch.object(Series, "targets", side_effect=AssertionError), \
                    patch.object(outer, "_CHUNK", 3):
                self.assertEqual(outer.outer_support_pin(rows, partition=role),
                                 self.args["expected_" + role + "_sha256"])
            stats = self.args[role]["primary"]
            self.assertEqual([r.minutes for r in stats if r.participant == "private-b"], [30])
            self.assertFalse(any(r.participant == "private-c" for r in stats))
        combined = {k: v + self.args["holdout"][k] for k, v in self.args["test"].items()}
        expected = forecast_family(**combined, **OPTIONS)
        test = {k: reversed(v) for k, v in self.args["test"].items()}
        actual = outer.outer_family(**(self.args | dict(test=test)), **OPTIONS)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["family_size"], 9)
        self.assertNotIn("private-", json.dumps(actual, allow_nan=False))

    def test_genuine_validation_stats_even_when_all_arms_agree(self):
        rows = adapter("test")
        group = [copy(s) for s in rows.data.series]
        for s in group:
            s.partition = "validation"
        validation = Windows(group, rows.data.stats)
        bad = models(participant_stats(validation, pairs(ValidationRows(validation))))
        # All counts, participant labels and even measured values agree.
        self.assertEqual([v.count for v in bad["primary"]],
                         [v.count for v in self.args["test"]["primary"]])
        combined = {k: v + self.args["holdout"][k] for k, v in bad.items()}
        self.assertEqual(forecast_family(**combined, **OPTIONS)["family_size"], 9)
        self.reject(test=bad)

    def test_wrong_pins_role_or_arm(self):
        self.reject(expected_test_sha256=self.args["expected_holdout_sha256"],
                    expected_holdout_sha256=self.args["expected_test_sha256"])
        self.reject(expected_holdout_sha256=None)
        self.reject(test=self.args["holdout"], holdout=self.args["test"])
        self.reject(test={"primary": self.args["test"]["primary"]})
        with self.assertRaises(TypeError):
            outer.outer_family(test=self.args["test"], holdout=self.args["holdout"])
        rows = adapter("test")
        for role in ("validation", "holdout"):
            with self.assertRaises(ValueError):
                outer.outer_support_pin(rows, partition=role)
        with patch.object(rows.data.series[0], "scenario", "no_events", create=True):
            with self.assertRaises(ValueError):
                outer.outer_support_pin(rows, partition="test")

    def test_missing_duplicate_and_relabelled_even_in_all_arms(self):
        for role in ("test", "holdout"):
            stats = self.args[role]["primary"]
            a, *rest = stats
            for bad in (rest, stats + [a], [replace(a, participant="private-d"), *rest],
                        [replace(a, count=a.count+1), *rest],
                        [replace(a, origin_fingerprint="1"*64), *rest]):
                self.reject(**{role: models(bad)})
            self.reject(**{role: self.args[role] | {"global_linear": rest}})

    def test_exact_source_precision_and_year_identity(self):
        rows = adapter("test")
        s = next(s for s in rows.data.series if s.record.dataset == "Ohio2018")
        pin = self.args["expected_test_sha256"]
        old = s.values[29]
        s.values[29] = np.nextafter(old, np.inf)
        self.assertEqual(np.float32(old), np.float32(s.values[29]))
        self.assertNotEqual(outer.outer_support_pin(rows, partition="test"), pin)
        self.reject(test=models(_participant_stats(rows, pairs(rows))))
        s.values[29] = old
        s.times[40] -= 1
        s.origins = s._origins()
        self.assertNotEqual(outer.outer_support_pin(rows, partition="test"), pin)
        rows = adapter("test")
        a, b = rows.data.series[:2]
        a.record, b.record = b.record, a.record
        self.assertNotEqual(outer.outer_support_pin(rows, partition="test"), pin)


if __name__ == "__main__":
    unittest.main()
