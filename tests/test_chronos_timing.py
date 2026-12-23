"""Synthetic CPU fixtures only. The fake never loads a model or accesses a GPU."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.chronos_reference import validation_sample
from trainers.chronos_timing import time_chronos


PIN = "a" * 64


def series(dataset, person, base, n=120, role="validation"):
    record = Recording(dataset, person, "private-visit", Path(), Clinical(dataset, "type1"))
    ts = pd.date_range("2024-01-01", periods=n, freq=f"{record.cadence}min")
    frame = pd.DataFrame(dict(timestamp=ts, cbg=base + np.arange(n)*.1))
    return Series(record, role, frame, Settings(steps=528))


def fixture(n=None, reverse=False):
    stats = TrainingStats([series("Ohio2018", "training", 90, role="train")])
    parts = [series("Ohio2018", "private-a", 100, n=n if n else 120)]
    if n is None:
        parts += [series("Ohio2020", "private-b", 150), series("AI4Food", "private-c", 200)]
    data = Windows(parts[::-1] if reverse else parts, stats)
    return validation_sample(data, split=PIN, expected_split=PIN, expected={s.cohort for s in parts})


class Fake:
    def __init__(self, bad=None):
        self.model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        self.calls = []
        self.bad = bad

    def predict(self, context, /, **kw):
        if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            raise AssertionError("Expected inference mode")
        samples = torch.rand(len(context), 20, 24)
        self.calls.append((context.clone(), kw, samples.clone(), random.random(), np.random.rand()))
        if self.bad == "error":
            raise RuntimeError("synthetic failure")
        if self.bad == "shape":
            return samples[:, :19]
        if self.bad == "nan":
            samples[0, 0, 0] = torch.nan
        return samples


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.default_generator.set_state,
                        torch.random.default_generator.get_state())
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        # Any attempt to use the accelerator branch on CPU is a test failure.
        blocked = patch("trainers.chronos_timing.torch.cuda", spec_set=[])
        blocked.start()
        self.addCleanup(blocked.stop)

    def test_paired_strata_budget_and_private_output(self):
        view, pipeline = fixture(), Fake()
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            report = time_chronos(pipeline, view, expected_split=PIN)
        self.assertEqual(stream.getvalue(), "")
        self.assertEqual(set(report), {"origins", "batches_per_history", "samples", "histories"})
        self.assertEqual(report["origins"], 32)
        self.assertEqual(report["batches_per_history"], 2)
        self.assertEqual(report["samples"], 20)
        self.assertNotIn("private", json.dumps(report, allow_nan=False))
        self.assertEqual(set(report["histories"]), {"512", "6"})
        for timing in report["histories"].values():
            self.assertEqual(set(timing), {"wall_seconds", "peak_allocated_mib", "peak_reserved_mib"})
            self.assertGreater(timing["wall_seconds"], 0)
            self.assertIsNone(timing["peak_allocated_mib"])
            self.assertIsNone(timing["peak_reserved_mib"])
        self.assertEqual([tuple(c[0].shape) for c in pipeline.calls],
                         [(16, 512), (16, 512), (16, 6), (16, 6)])
        for context, kw, *_ in pipeline.calls:
            self.assertEqual(kw, dict(prediction_length=24, num_samples=20, temperature=1.,
                                      top_k=50, top_p=1., limit_prediction_length=True))
            self.assertTrue(torch.isfinite(context[:, -1]).all())
        for a, b in zip(pipeline.calls[:2], pipeline.calls[2:]):
            torch.testing.assert_close(a[0][:, -6:], b[0], equal_nan=True)
            torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)
        last = torch.cat([c[0][:, -1] for c in pipeline.calls[:2]])
        self.assertEqual(len(torch.unique(last)), 32)
        self.assertEqual([int((last >= bound).sum()) for bound in (100, 150, 200)], [32, 24, 16])

    def test_short_and_partial_batches(self):
        for n, sizes in ((48, [1]), (63, [16]), (64, [16, 1])):
            pipeline = Fake()
            result = time_chronos(pipeline, fixture(n), expected_split=PIN)
            self.assertEqual(result["origins"], n-47)
            self.assertEqual([len(c[0]) for c in pipeline.calls], sizes*2)

    def test_replays_and_restores_rng_even_after_errors(self):
        first, second, failed = Fake(), Fake(), Fake("error")
        before = torch.random.default_generator.get_state(), random.getstate(), np.random.get_state()
        time_chronos(first, fixture(), expected_split=PIN)
        time_chronos(second, fixture(reverse=True), expected_split=PIN)
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            time_chronos(failed, fixture(), expected_split=PIN)
        self.assertTrue(torch.equal(before[0], torch.random.default_generator.get_state()))
        self.assertEqual(before[1], random.getstate())
        np.testing.assert_equal(before[2], np.random.get_state())
        for a, b in zip(first.calls, second.calls):
            torch.testing.assert_close(a[0], b[0], equal_nan=True)
            self.assertTrue(torch.equal(a[2], b[2]))
            self.assertEqual(a[3:], b[3:])
        self.assertEqual(first.calls[0][3], random.Random(42).random())

    def test_reject_tags_and_tampering_before_inference(self):
        pipeline = Fake()
        for field, bad in (("scenario", "no_events"), ("scenario_seed", 43),
                           ("partition", "train"), ("_chronos_split", "b"*64),
                           ("_chronos_support", ()), ("augment", True)):
            view = fixture()
            setattr(view, field, bad)
            with self.assertRaises(ValueError):
                time_chronos(pipeline, view, expected_split=PIN)
        for field in ("scenario", "scenario_seed", "_chronos_sample"):
            view = fixture()
            delattr(view.series[0], field)
            with self.assertRaises(ValueError):
                time_chronos(pipeline, view, expected_split=PIN)
        view = fixture()
        view.series[0].origins = view.series[0].origins[:-1]
        with self.assertRaises(ValueError):
            time_chronos(pipeline, view, expected_split=PIN)
        self.assertFalse(pipeline.calls)

    def test_reject_training_and_bad_predictions(self):
        view = fixture()
        for model in (Fake().model.train(), Fake().model.requires_grad_(True)):
            pipeline = Fake()
            pipeline.model = model
            with self.assertRaises(ValueError):
                time_chronos(pipeline, view, expected_split=PIN)
            self.assertFalse(pipeline.calls)
        for bad in ("nan", "shape"):
            pipeline = Fake(bad)
            with self.assertRaises(ValueError):
                time_chronos(pipeline, view, expected_split=PIN)
            self.assertEqual(len(pipeline.calls), 1)
