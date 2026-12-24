"""CPU-only synthetic Chronos contract. No model downloads or Chronos import."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import HORIZONS, Series, Settings, TrainingStats, Windows
from trainers.chronos_reference import _predict, prediction_batches, validation_sample
from trainers.origin_stats import ValidationRows, participant_stats


SPLIT = "a" * 64


class Fake:
    def __init__(self):
        self.calls = []

    def predict(self, context, /, **kwargs):
        self.calls.append((context.clone(), kwargs, torch.is_grad_enabled()))
        return (torch.arange(20., 0., -1)[None, :, None] + 100).expand(len(context), 20, 24)


def series(person="p", source="Ohio2018", visit="v", n=220, role="validation", gap=False):
    record = Recording(source, person, visit, Path(), Clinical(source, "type1"))
    times = pd.date_range("2024-01-01", periods=n, freq=f"{record.cadence}min", tz="UTC")
    frame = pd.DataFrame(dict(timestamp=times, cbg=100. + np.arange(n) % 33))
    if gap:
        frame.loc[42, "cbg"] = np.nan
    return Series(record, role, frame, Settings(steps=528))


def sample(data, **kw):
    options = dict(split=SPLIT, expected_split=SPLIT, expected={"Ohio"})
    return validation_sample(data, **{**options, **kw})


class ChronosReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = TrainingStats([series(role="train")])

    def test_pooled_budget_order_invariance_and_unmodified_windows(self):
        visits = [series(), series(source="Ohio2020"), series(person="other", n=57)]
        original = Windows(visits, self.stats)
        before = [s.origins.copy() for s in visits]
        with patch.object(TrainingStats, "__init__", side_effect=AssertionError):
            view = sample(original)
        self.assertIsInstance(view, Windows)
        self.assertIsNot(view.stats, original.stats)
        self.assertEqual(view.stats.state(), original.stats.state())
        self.assertFalse(view.augment or view.withhold)
        self.assertEqual(len(view), 128 + 10)
        for s, prior in zip(visits, before):
            np.testing.assert_array_equal(s.origins, prior)
        def identity(v):
            return [(s.record.key, s.origins.tolist()) for s in v.series]
        self.assertEqual(identity(view), identity(sample(Windows(visits[::-1], self.stats))))
        self.assertEqual(identity(sample(Windows(visits[:2], self.stats))),
                         [r for r in identity(view) if r[0][1] == "p"])
        self.assertEqual(len(view.series), 3)
        for s in view.series:
            self.assertFalse(s.origins.flags.writeable)
            self.assertTrue((np.diff(s.origins) > 0).all())
            source = next(t for t in visits if t.record.key == s.record.key)
            self.assertIs(source.values, s.values)
            for origin in s.origins:
                self.assertTrue(np.isfinite(source.targets(origin)[0][np.array(HORIZONS)-1]).all())

    def test_measured_only_with_gaps_and_fifteen_minute_cadence(self):
        for name in ("Ohio2018", "AI4Food"):
            s = series(source=name, n=100, gap=True)
            view = sample(Windows([s], self.stats), expected={s.cohort})
            eligible = [t for t in s.origins if
                        np.isfinite(s.targets(t)[0][np.array(HORIZONS)-1]).all()]
            np.testing.assert_array_equal(view.series[0].origins, eligible)
            self.assertLess(len(view), len(s.origins))

    def test_pipeline_and_shared_support(self):
        data = Windows([series(n=60)], self.stats)
        view = sample(data)
        pipeline = Fake()
        outputs = []
        for history in (512, 6):
            batches = list(prediction_batches(pipeline, view, expected_split=SPLIT,
                                              history=history, batch_size=32))
            batch, values = batches[0]
            context, options, gradients = pipeline.calls[-1]
            self.assertEqual(options, dict(prediction_length=24, num_samples=20, temperature=1.,
                                           top_k=50, top_p=1., limit_prediction_length=True))
            self.assertFalse(gradients)
            self.assertEqual(context.shape, (len(view), history))
            self.assertTrue((values == 110.).all())
            torch.testing.assert_close(context[:, -1], torch.tensor(
                [float(100 + i % 33) for i in range(23, 36)]))
            if history == 512:
                self.assertTrue(context[0, :-24].isnan().all())
                self.assertTrue((batch["x"][0, -512:-24, 0] == -9).all())
            outputs.append(participant_stats(view, batches))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual([r.count for r in outputs[0]], [len(view)]*3)

    def test_sentinels_and_bad_outputs(self):
        x = torch.zeros(1, 512, 3)
        mask = torch.zeros_like(x, dtype=torch.bool)
        stats = SimpleNamespace(mean=[120], scale=[10])
        fake = Fake()
        batch = dict(x=x, masked=mask)
        x[0, -6:, 0] = torch.tensor([-9., 1., float("nan"), -1., 0., 2.])
        _predict(fake, batch, stats, 6)
        torch.testing.assert_close(fake.calls[0][0],
                                   torch.tensor([[float("nan"), 130., float("nan"), 110., 120., 140.]]),
                                   equal_nan=True)
        for bad in (-9., -6., float("nan"), float("inf")):
            x[0, -1, 0] = bad
            with self.assertRaises(ValueError):
                _predict(fake, batch, stats, 6)
        x[0, -1, 0] = 1.
        mask[0, 0, 1] = True
        with self.assertRaises(ValueError):
            _predict(fake, batch, stats, 6)
        mask.zero_()
        x[0, 0, 2] = -6.
        with self.assertRaises(ValueError):
            _predict(fake, batch, stats, 6)
        self.assertEqual(len(fake.calls), 1)
        x.zero_()
        for bad in (torch.ones(1, 19, 24), torch.full((1, 20, 24), float("nan"))):
            with patch.object(fake, "predict", return_value=bad), self.assertRaises(ValueError):
                _predict(fake, batch, stats, 512)

    def test_frozen_only_and_identity_guards(self):
        data = Windows([series()], self.stats)
        view = sample(data)
        for wrong in (Windows([series(role="train")], self.stats),
                      Windows([series(role="test")], self.stats),
                      Windows([series(source="Shanghai_T1DM")], self.stats),
                      Windows([series()], self.stats, withhold=("bolus",)),
                      Windows([series(), series()], self.stats), view):
            with self.assertRaises(ValueError):
                sample(wrong)
        for kw in (dict(split="b"*64), dict(split="bad", expected_split="bad"),
                   dict(purpose="tune"), dict(expected={"Ohio", "T1DEXI"})):
            with self.assertRaises(ValueError):
                sample(data, **kw)
        fake = Fake()
        for bad, options in ((data, {}), (view, dict(expected_split="b"*64)),
                             (view, dict(purpose="fit")), (view, dict(history=24))):
            with self.assertRaises(ValueError):
                list(prediction_batches(fake, bad, **{"expected_split": SPLIT, **options}))
        view.series[0].origins = view.series[0].origins[:-1]
        with self.assertRaises(ValueError):
            list(prediction_batches(fake, view, expected_split=SPLIT))
        self.assertFalse(fake.calls)

    def test_frozen_pipeline_and_other_model_preserve_support(self):
        view = sample(Windows([series(n=66), series(source="Ohio2020", n=66)], self.stats))
        pipeline = Fake()
        pipeline.model = torch.nn.Identity()
        with self.assertRaises(ValueError):
            list(prediction_batches(pipeline, view, expected_split=SPLIT))
        self.assertFalse(pipeline.calls)
        pipeline.model.eval()
        ref = participant_stats(view, prediction_batches(pipeline, view, expected_split=SPLIT))
        loader = torch.utils.data.DataLoader(ValidationRows(view), batch_size=7)
        other = participant_stats(view, ((b, torch.full_like(b["future"], 115.)) for b in loader))
        self.assertEqual([(r.count, r.origin_fingerprint) for r in ref],
                         [(r.count, r.origin_fingerprint) for r in other])

    def test_sample_cannot_enter_fitting_perturbations_or_alarm_calibration(self):
        from trainers.native_run import input_digest, validation_scenario
        from trainers.validation_predictions import predict_validation
        from trainers.validation_perturbations import validation_view
        from trainers.native import build
        from trainers.native_pilot import PLAN
        data = Windows([series(n=60)], self.stats)
        view = sample(data)
        train = Windows([series(role="train")], self.stats)
        self.assertNotEqual(input_digest(view), input_digest(data))
        with self.assertRaises(ValueError):
            input_digest(train, view)
        with self.assertRaises(ValueError):
            validation_view(view, "meal_delay_30")
        model = build(train, PLAN).eval().requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "alarms"):
            predict_validation(model, view, expected={"Ohio"})
        result = predict_validation(model, view, expected={"Ohio"}, alarms=False)
        self.assertEqual(result.scenario, "chronos_sample")
        self.assertFalse(result.visits)
        with self.assertRaises(ValueError):
            validation_scenario(Windows(view.series, self.stats))
        del view.scenario, view.scenario_seed
        for s in view.series:
            del s.scenario, s.scenario_seed
        with self.assertRaises(ValueError):
            validation_scenario(view)
