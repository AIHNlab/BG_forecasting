"""Generated native series and a CPU stub only. No model or source loading."""
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.chronos_reference import validation_sample
from trainers.native_run import input_digest
from trainers.outer_chronos import (alignment_report, full_prediction_digest, outer_sample,
                                    paired_batches, prediction_batches)
from trainers.outer_forecasts import _OuterRows


def series(source="Ohio2018", person="private", n=160, role="test"):
    record = Recording(source, person, "testing", Path(), Clinical(source, "type1"))
    times = pd.date_range("2022-01-01", periods=n, freq=f"{record.cadence}min")
    df = pd.DataFrame(dict(timestamp=times, cbg=100. + np.arange(n) % 40))
    if n > 60:
        df.loc[52, "cbg"] = np.nan
    return Series(record, role, df, Settings(steps=528))


def adapter(*parts):
    stats = TrainingStats.from_state(dict(mean=[110., 0., 0.], scale=[5., 1., 1.],
                                          count=[10, 0, 0], tokens=[]))
    data = Windows(list(parts), stats)
    return _OuterRows(data, partition=data.partition, settings=data.cfg,
                      expected_visits=[s.record.key for s in parts],
                      expected_cohorts={s.cohort for s in parts})


class Stub:
    def __init__(self):
        self.model = torch.nn.Identity().eval()
        self.calls = []

    def predict(self, context, /, **kwargs):
        self.calls.append((context.clone(), kwargs, torch.is_grad_enabled()))
        return context[:, -1, None, None] + torch.arange(20.)[None, :, None].expand(-1, -1, 24)


class OuterChronosTests(unittest.TestCase):
    def setUp(self):
        self.rows = adapter(series("Ohio2020"), series(), series(person="other", n=55))
        self.pin = input_digest(self.rows.data)
        self.sample = outer_sample(self.rows, expected_inputs=self.pin)
        self.stub = Stub()

    def stream(self, **kwargs):
        return prediction_batches(self.stub, self.rows, self.sample, expected_inputs=self.pin,
                                  **kwargs)

    def test_identical_validation_algorithm_and_reordering(self):
        def keys(rows, selection):
            return [(item["dataset"], item["person"], item["visit"], item["origin"])
                    for item in (rows[i] for i in selection.indices)]
        parts = []
        for source in self.rows.data.series:
            item = copy(source)
            item.partition = "validation"
            parts.append(item)
        validation = Windows(parts, self.rows.data.stats)
        view = validation_sample(validation, split="a"*64, expected_split="a"*64, expected={"Ohio"})
        expected = [(*s.record.key, int(t)) for s in view.series for t in s.origins]
        self.assertEqual(keys(self.rows, self.sample), expected)
        self.assertEqual(len(set(expected)), 128 + 8)
        reversed_rows = adapter(*self.rows.data.series[::-1])
        other = outer_sample(reversed_rows, expected_inputs=input_digest(reversed_rows.data))
        self.assertEqual(keys(reversed_rows, other), expected)
        self.assertNotEqual(self.sample.binding, other.binding)
        self.assertNotEqual(self.sample.indices, other.indices)
        with self.assertRaises(ValueError):
            outer_sample(reversed_rows, expected_inputs=self.pin)
        with self.assertRaises(ValueError):
            validation_sample(self.rows.data, split="a"*64, expected_split="a"*64, expected={"Ohio"})

    def test_stream_and_exact_full_row_comparator(self):
        full = np.arange(len(self.rows)*24, dtype="f").reshape(-1, 24)
        full.flags.writeable = False
        digest = full_prediction_digest(full, expected_inputs=self.pin)
        for history in (512, 6):
            self.stub.calls.clear()
            iterator = paired_batches(self.sample, self.stream(history=history, batch_size=17),
                                      full, history=history, expected_prediction_digest=digest)
            self.assertFalse(self.stub.calls)
            seen = []
            for indices, point, baseline in iterator:
                seen.extend(indices)
                np.testing.assert_array_equal(baseline, full[list(indices)])
                x, kw, grad = self.stub.calls[-1]
                self.assertEqual(x.shape, (len(indices), history))
                self.assertFalse(grad)
                self.assertEqual(kw, dict(prediction_length=24, num_samples=20, temperature=1.,
                                          top_k=50, top_p=1., limit_prediction_length=True))
                expected = [self.rows[i]["x"][-1, 0]*5 + 110 + 9 for i in indices]
                np.testing.assert_allclose(point[:, 0].numpy(), expected)
            self.assertEqual(tuple(seen), self.sample.indices)

    def test_holdout_complete_targets_and_aggregate_only(self):
        rows = adapter(series("Shanghai_T1DM", n=70, role="holdout"),
                       series("Shanghai_T1DM", "short", n=10, role="holdout"))
        pin = input_digest(rows.data)
        sample = outer_sample(rows, expected_inputs=pin)
        self.assertTrue(all(np.isfinite(rows[i]["future"][[5, 11, 23]]).all() for i in sample.indices))
        stream = prediction_batches(self.stub, rows, sample, expected_inputs=pin)
        report = alignment_report(sample, stream, history=512)
        self.assertEqual(report["partition"], "holdout")
        self.assertEqual((report["participants"], report["sampled_participants"]), (2, 1))
        self.assertNotIn("private", repr(sample) + json.dumps(report))
        self.assertNotIn(pin, json.dumps(report))
        with self.assertRaises(ValueError):
            alignment_report(self.sample, prediction_batches(self.stub, rows, sample,
                                                            expected_inputs=pin), history=512)

    def test_bad_pins_and_tampering_before_prediction(self):
        for bad in ("a"*64, None, "bad"):
            with self.assertRaises(ValueError):
                outer_sample(self.rows, expected_inputs=bad)
        for history in (24, True):
            with self.assertRaises(ValueError):
                list(self.stream(history=history))
        for invalid in (replace(self.sample, indices=self.sample.indices[::-1]),
                        replace(self.sample, partition="holdout")):
            with self.assertRaises(ValueError):
                list(prediction_batches(self.stub, self.rows, invalid, expected_inputs=self.pin))
        self.stub.model.train()
        with self.assertRaises(ValueError):
            list(self.stream())
        self.stub.model.eval()
        self.rows.data.stats.scale[0] += 1
        with self.assertRaises(ValueError):
            list(self.stream())
        self.rows.data.series[0].values[0] += 1
        with self.assertRaises(ValueError):
            outer_sample(self.rows, expected_inputs=self.pin)
        self.assertFalse(self.stub.calls)

    def test_reject_missing_support_duplicate_replay_and_changed_forecasts(self):
        short = adapter(series(n=31))
        with self.assertRaises(ValueError):
            outer_sample(short, expected_inputs=input_digest(short.data))
        batches = list(self.stream())
        first = batches[0]
        shortened = replace(self.sample, indices=first.indices)
        with self.assertRaises(ValueError):
            alignment_report(shortened, [first], history=512)
        for bad in (batches[:-1], batches + batches[:1], batches[::-1],
                    [replace(first, history=6)] + batches[1:],
                    [replace(first, predictions=torch.full_like(first.predictions, torch.nan))] + batches[1:]):
            with self.assertRaises(ValueError):
                alignment_report(self.sample, bad, history=512)
        full = np.arange(len(self.rows)*24, dtype="f").reshape(-1, 24)
        digest = full_prediction_digest(full, expected_inputs=self.pin)
        full.flags.writeable = False
        for bad in (full[::-1], full[:-1]):
            with self.assertRaises(ValueError):
                list(paired_batches(self.sample, batches, bad, history=512,
                                    expected_prediction_digest=digest))
