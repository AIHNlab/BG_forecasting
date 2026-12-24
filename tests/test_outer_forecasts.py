"""Generated native samples only. No raw sources or models."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.linear_batches import glucose_batches
from trainers.origin_stats import ValidationRows, participant_stats
from trainers.outer_forecasts import _OuterRows, _participant_stats


CFG = Settings(steps=48)


def series(dataset="Ohio2018", visit="testing", role="test", person="p", tie=False):
    record = Recording(dataset, person, visit, Path(), Clinical(dataset, "type1"))
    times = pd.date_range("2020-01-01", periods=55, freq=f"{record.cadence}min")
    frame = pd.DataFrame(dict(timestamp=times, cbg=100. + np.arange(len(times))))
    if tie:
        frame.loc[29, "timestamp"] -= pd.Timedelta(seconds=120)
        frame.loc[55] = [times[29] + pd.Timedelta(seconds=120), 500.]
    return Series(record, role, frame, CFG)


def adapter(data, **changes):
    args = dict(partition=data.partition, settings=CFG,
                expected_cohorts={s.cohort for s in data.series},
                expected_visits=[s.record.key for s in data.series])
    return _OuterRows(data, **{**args, **changes})


def pairs(rows, reverse=False, error=2.):
    order = range(len(rows)-1, -1, -1) if reverse else range(len(rows))
    for batch in DataLoader(rows, sampler=order, batch_size=7 if reverse else 13):
        yield batch, torch.nan_to_num(batch["future"]) + error


class OuterForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = TrainingStats([series(role="train", visit="training")])

    def test_sources_order_support_and_validation_isolation(self):
        visits = [series(), series("Ohio2020"), series(person="q")]
        rows = adapter(Windows(visits, self.stats))
        a = _participant_stats(rows, pairs(rows))
        self.assertEqual([r.count for r in a], [52, 40, 16, 26, 20, 8])
        self.assertTrue(all(r.squared_error_sum == 4*r.count for r in a))
        other = adapter(Windows(visits[::-1], self.stats))
        self.assertEqual(a, _participant_stats(other, pairs(other, reverse=True)))
        with self.assertRaises(ValueError):
            ValidationRows(rows.data)
        val = deepcopy(rows.data)
        val.partition = "validation"
        for s in val.series:
            s.partition = "validation"
        ref = participant_stats(val, pairs(ValidationRows(val)))
        for x, y in zip(a, ref):
            self.assertEqual((x.count, x.squared_error_sum), (y.count, y.squared_error_sum))
            self.assertNotEqual(x.origin_fingerprint, y.origin_fingerprint)

    def test_holdout_partial_15_minute_and_linear_identity(self):
        visits = [series("Shanghai_T1DM", v, "holdout") for v in ("a", "b")]
        rows = adapter(Windows(visits, self.stats))
        batch, _ = next(pairs(rows))
        self.assertTrue(torch.isnan(batch["future"][:, 0]).all())
        expected = _participant_stats(rows, pairs(rows))
        self.assertEqual([r.count for r in expected], [92, 88, 80])
        linear = ((b, torch.nan_to_num(b["future"]) + 2.)
                  for b in glucose_batches(rows.data, 11, with_origins=True))
        self.assertEqual(expected, _participant_stats(rows, linear))
        different = _participant_stats(rows, pairs(rows, error=3.))
        self.assertEqual([r.origin_fingerprint for r in expected],
                         [r.origin_fingerprint for r in different])

    def test_tie_boundary_and_exact_source_fingerprint(self):
        rows = adapter(Windows([series(tie=True)], self.stats))
        batch, _ = next(pairs(rows))
        self.assertEqual(batch["offsets"][0, 5], -120.)
        self.assertEqual(batch["future"][0, 5], 129.)
        a = _participant_stats(rows, pairs(rows))
        changed = deepcopy(rows.data)
        changed.series[0].values[29] += 1e-9
        other = adapter(changed)
        b = _participant_stats(other, pairs(other))
        self.assertEqual(a[0].squared_error_sum, b[0].squared_error_sum)
        self.assertNotEqual(a[0].origin_fingerprint, b[0].origin_fingerprint)

    def test_reject_injections_replays_and_gaps(self):
        rows = adapter(Windows([series(tie=True)], self.stats))
        for issue in ("dataset", "visit", "origin", "tie", "missing", "unused", "extra",
                      "offset", "replay", "omission"):
            stream = list(pairs(rows))
            b, _ = stream[0]
            if issue == "dataset":
                del b["dataset"]
            elif issue == "visit":
                b["visit"][0] = "other"
            elif issue == "origin":
                b["origin"][0] += 1
            elif issue == "tie":
                b["future"][0, 5], b["offsets"][0, 5] = 500., 120.
            elif issue == "missing":
                b["future"][0, 5] = b["offsets"][0, 5] = float("nan")
            elif issue == "unused":
                b["future"][0, 0] += 1.
            elif issue == "extra":
                last = stream[-1][0]
                last["future"][-1, -1], last["offsets"][-1, -1] = 100., 0.
            elif issue == "offset":
                b["offsets"][0, 5] += 1.
            elif issue == "replay":
                stream.append(stream[0])
            else:
                stream.pop()
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                _participant_stats(rows, stream)

    def test_canonical_withhold(self):
        for source in (series(), series("Glucobench_Broll", role="holdout")):
            data = Windows([source], self.stats)
            rows = adapter(data)
            for value in (0, False, (), None, type("Custom", (list,), {})(), np.array([0]), [1]):
                with self.subTest(partition=data.partition, kind=type(value)):
                    data.withhold = value
                    with self.assertRaises(ValueError):
                        adapter(data)
                    with self.assertRaises(ValueError):
                        rows._check()

    def test_reject_invalid_windows(self):
        for group in ([series(), series()], [series("unknown")], [series(visit="training")],
                      [series(role="validation")], [series(), series("Glucobench_Broll")],
                      [series(role="holdout")]):
            with self.assertRaises(ValueError):
                adapter(Windows(group, self.stats))
        base = Windows([series()], self.stats)
        for kwargs in (dict(expected_visits=[]), dict(settings=replace(CFG, seed=44)),
                       dict(expected_cohorts={"Ohio", "T1DEXI"}), dict(partition="holdout")):
            with self.assertRaises(ValueError):
                adapter(base, **kwargs)
        for field in ("augment", "withhold", "scenario", "_chronos_split"):
            data = deepcopy(base)
            setattr(data, field, True)
            with self.assertRaises(ValueError):
                adapter(data)
        for field, value in (("cohort", "AI4Food"), ("cadence", 3), ("partition", "holdout"),
                             ("_chronos_sample", False), ("scenario_seed", 42),
                             ("origins", base.series[0].origins[1:])):
            data = deepcopy(base)
            setattr(data.series[0], field, value)
            data.ends[0] = len(data.series[0].origins)
            with self.assertRaises(ValueError):
                adapter(data)
