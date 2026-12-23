"""Synthetic native Windows and frozen physical-unit predictions, CPU only."""
from copy import copy
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.native_metrics import Metrics
from trainers.origin_stats import ValidationRows, participant_stats
from trainers.paired_rmse import compare


def series(source="Ohio2018", visit="v", person="p", role="validation"):
    record = Recording(source, person, visit, Path(), Clinical(source, "type1"))
    times = pd.date_range("2024-01-01", periods=55, freq="5min", tz="UTC")
    frame = pd.DataFrame(dict(timestamp=times, cbg=100. + np.arange(len(times))))
    return Series(record, role, frame, Settings(steps=48))


def pairs(data, size=12, reverse=False, error=2., adapter=True):
    view = ValidationRows(data) if adapter else data
    order = list(range(len(data)))
    for batch in DataLoader(view, batch_size=size, sampler=order[::-1] if reverse else order):
        pred = torch.nan_to_num(batch["future"]) + error
        yield batch, pred


class MetricBatchTests(unittest.TestCase):
    def test_mismatched_batches_cannot_change_state(self):
        y = torch.zeros(2, 24)
        p = torch.ones_like(y)
        b = dict(cohort=["x", "x"], person=["a", "b"], future=y)
        m = Metrics()
        m.add(b, p, (torch.zeros(2), torch.zeros(2, 1)))
        before = m.report(["x"])
        for change, pred, alarms in [
            ({}, p[:1], None), ({"future": y[:1]}, p, None),
            ({"person": ["a"]}, p, None), ({"cohort": ["x"] * 3}, p, None),
            ({"person": "ab"}, p, None), ({}, p.unsqueeze(-1), None),
            ({}, p, (torch.ones(1), torch.ones(2))),
            ({}, p, (torch.ones(1, 2), torch.ones(2))),
            ({}, p, (torch.ones(2),)),
        ]:
            with self.assertRaises(ValueError):
                m.add({**b, **change}, pred, alarms)
            self.assertEqual(m.report(["x"]), before)
        m.add(dict(cohort=["x"], person=["c"], future=y[:1]), p[:1])
        self.assertEqual(m.report(["x"])["cohorts"]["x"]["windows"], [3, 3, 3])


class OriginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = TrainingStats([series(role="train")])

    def test_order_batch_size_mask_and_native_parity(self):
        data = Windows([series(), series(visit="v2"), series(person="q")], self.stats)
        a = participant_stats(data, pairs(data))
        b = participant_stats(data, pairs(data, size=7, reverse=True, adapter=False))
        self.assertEqual(a, b)
        self.assertEqual([r.count for r in a], [52, 40, 16, 26, 20, 8])
        self.assertTrue(all(r.squared_error_sum == 4*r.count for r in a))
        metrics = Metrics()
        for batch, pred in pairs(data):
            metrics.add(batch, pred)
        other = participant_stats(data, pairs(data, error=0.))
        result = compare(a, other, expected_cohorts={"Ohio"}, draws=64)
        self.assertEqual(result["macro"]["mean"]["difference"], metrics.report({"Ohio"})["score"])
        self.assertEqual(result["cohorts"]["Ohio"]["windows"],
                         metrics.report({"Ohio"})["cohorts"]["Ohio"]["windows"])

    def test_source_year_and_visit_distinguish_same_clock(self):
        first, second = series(), series("Ohio2020")
        data = Windows([first, second], self.stats)
        rows = participant_stats(data, pairs(data))
        self.assertEqual(rows[0].count, 52)
        with self.assertRaises(ValueError):
            participant_stats(data, pairs(data, adapter=False))
        reversed_data = Windows([second, first], self.stats)
        self.assertEqual(rows, participant_stats(reversed_data, pairs(reversed_data)))
        variants = [Windows([first, series(visit="v2")], self.stats),
                    Windows([first, series("Ohio2020", visit="v2")], self.stats)]
        for variant in variants:
            with self.assertRaises(ValueError):
                compare(rows, participant_stats(variant, pairs(variant)),
                        expected_cohorts={"Ohio"}, draws=16)

    def test_equal_count_different_mask_target_or_offset(self):
        data = Windows([series()], self.stats)
        rows = participant_stats(data, pairs(data))
        for field in ("future", "offsets", "mask"):
            batch, pred = next(pairs(data, 100))
            if field == "mask":
                for key in ("future", "offsets"):
                    batch[key][[0, -1], 5] = batch[key][[-1, 0], 5]
            else:
                batch[field][0, 5] += 1
            changed = participant_stats(data, [(batch, pred)])
            self.assertEqual(rows[0].count, changed[0].count)
            self.assertEqual(rows[1:], changed[1:])
            with self.assertRaises(ValueError):
                compare(rows, changed, expected_cohorts={"Ohio"}, draws=16)

    def test_absent_horizons_unscored_columns_and_invalid_forecast(self):
        data = Windows([series()], self.stats)
        batch, pred = next(pairs(data, 100))
        batch["future"][:, 23] = batch["offsets"][:, 23] = float("nan")
        pred[:, 0] = float("nan")
        rows = participant_stats(data, [(batch, pred)])
        self.assertEqual([r.minutes for r in rows], [30, 60])
        with self.assertRaises(ValueError):
            compare(rows, rows, expected_cohorts={"Ohio"}, draws=16)
        pred[-1, 23] = float("nan")
        with self.assertRaises(ValueError):
            participant_stats(data, [(batch, pred)])

    def test_reject_replay_incomplete_foreign_or_malformed_batches(self):
        data = Windows([series()], self.stats)
        batches = list(pairs(data))
        batch, pred = batches[0]
        for bad in (batches[:-1], batches + batches[:1], [(batch, pred[:, :3])],
                    [(dict(batch, origin=batch["origin"].double()), pred)],
                    [(dict(batch, visit=["unknown"] * len(pred)), pred)]):
            with self.assertRaises(ValueError):
                participant_stats(data, bad)
        batch["origin"][0] += 1
        with self.assertRaises(ValueError):
            participant_stats(data, batches)
        for role in ("train", "test", "holdout"):
            invalid = copy(data)
            invalid.partition = role
            with self.assertRaises(ValueError):
                participant_stats(invalid, [])

    def test_fixed_encoding_and_numpy_input(self):
        data = Windows([series()], self.stats)
        batch, pred = next(pairs(data, 100))
        for key in ("future", "offsets", "origin"):
            batch[key] = batch[key].numpy()
        rows = participant_stats(data, [(batch, pred.numpy())])
        self.assertEqual(rows[0].origin_fingerprint,
                         "3796fd0117c520393ba2c12174f3a3ab359b3fb67aad98b0042d0dfce62838ac")
