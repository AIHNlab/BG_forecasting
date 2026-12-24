"""Synthetic CPU checks only, including in-memory frozen model stand-ins."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.frozen_linear import freeze_linear, load_linear
from trainers.native import build, forward, lstm_plan, lstm_windows
from trainers.native_linear import Linear
from trainers.native_metrics import Metrics
from trainers.native_pilot import PLAN
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _cpu_output, _predict_linear, _predict_outer


CFG = Settings(steps=72)
SMALL = replace(PLAN, token_size=16, encoder_layers=1)


def make(name, role):
    record = Recording(name, role, "testing" if role == "test" else "v", Path(), Clinical(name))
    times = pd.date_range("2022", periods=52, freq=f"{record.cadence}min")
    return Series(record, role, pd.DataFrame(dict(timestamp=times,
                  cbg=120. + 15*np.sin(np.arange(len(times))))), CFG)


def adapter(data):
    return _OuterRows(data, partition=data.partition, settings=data.cfg,
                      expected_cohorts={s.cohort for s in data.series},
                      expected_visits={s.record.key for s in data.series})


def frozen(data, plan):
    return build(data, plan).eval().requires_grad_(False)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        train = [make(k, "train") for k in ("Ohio2018", "AI4Food")]
        stats = TrainingStats(train)
        self.train = Windows(train, stats, augment=True)
        self.data = Windows([make(s.record.dataset, "test") for s in train], stats)
        self.rows = adapter(self.data)
        self.kw = dict(plan=SMALL, stats=stats.state(), settings=CFG, batch_size=17)

    def test_single_pass_order_units_and_heads(self):
        model = frozen(self.data, SMALL)
        with patch("trainers.outer_predict.forward", wraps=forward) as calls:
            output = _predict_outer(model, self.rows, retain=True, **self.kw)
        self.assertEqual(calls.call_count, (len(self.rows)+16)//17)
        self.assertFalse(output.predictions.flags.writeable)
        metrics = Metrics()
        start = 0
        for batch in DataLoader(self.rows, batch_size=17):
            _, point, high, low = forward(model, batch)
            y = point * self.data.stats.scale[0] + self.data.stats.mean[0]
            metrics.add(batch, y)
            span = slice(start, start+len(y))
            np.testing.assert_equal(output.predictions[span], y.numpy())
            for name, z in (("high", high), ("low", low)):
                np.testing.assert_equal(output.heads[name][span], z.double().sigmoid().flatten().numpy())
            start += len(y)
        self.assertEqual(output.report, metrics.report(self.rows.cohorts))
        self.assertIsNone(output.report["alarm_bce"])
        basic = _predict_outer(model, self.rows, **self.kw)
        self.assertIsNone(basic.heads)
        self.assertIsNone(basic.predictions)
        self.assertEqual(output.participants, basic.participants)

    def test_no_untrained_heads_and_lstm_settings(self):
        for plan in (replace(SMALL, optimize_alarms=False),
                     replace(SMALL, architecture="matched", mode="none"), lstm_plan(SMALL)):
            data = lstm_windows(self.data) if plan.architecture == "lstm" else self.data
            model = frozen(data, plan)
            kw = dict(self.kw, plan=plan, settings=data.cfg)
            output = _predict_outer(model, adapter(data), retain=True, **kw)
            self.assertIsNone(output.heads)
            self.assertEqual(output.predictions.shape, (len(data), 24))
            self.assertTrue(np.isfinite(output.predictions).all())
            if plan.architecture == "lstm":
                with self.assertRaises(ValueError):
                    _predict_outer(model, self.rows, **dict(kw, settings=CFG))

    def test_guards_order_and_nonfinite(self):
        model = frozen(self.data, SMALL)
        for change in (dict(stats={}), dict(plan=replace(SMALL, optimize_alarms=False)),
                       dict(settings=replace(CFG, seed=1)), dict(batch_size=True)):
            with self.assertRaises(ValueError):
                _predict_outer(model, self.rows, **dict(self.kw, **change))
        model.train()
        with self.assertRaises(ValueError):
            _predict_outer(model, self.rows, **self.kw)
        model.eval().requires_grad_(True)
        with self.assertRaises(ValueError):
            _predict_outer(model, self.rows, **self.kw)
        model.requires_grad_(False)
        shuffled = DataLoader(self.rows, sampler=range(len(self.rows)-1, -1, -1), batch_size=17)
        with patch("trainers.outer_predict.DataLoader", return_value=shuffled), self.assertRaises(ValueError):
            _predict_outer(model, self.rows, retain=True, **self.kw)
        for bad in (1, 2, 3):
            result = [None, torch.zeros(17, 24), torch.zeros(17, 1), torch.zeros(17, 1)]
            result[bad][0, 0] = torch.inf
            with patch("trainers.outer_predict.forward", return_value=result), self.assertRaises(ValueError):
                _predict_outer(model, self.rows, **self.kw)

    def test_cpu_default_and_device_guards(self):
        model = frozen(self.data, SMALL)
        # Constructing enabled CPU autocast can itself query CUDA availability.
        with patch("torch.cuda.is_available", return_value=False):
            ambient = torch.autocast("cpu", dtype=torch.bfloat16)
        with patch("torch.cuda.is_available", side_effect=AssertionError), \
                patch("torch.cuda.device_count", side_effect=AssertionError):
            ref = _predict_outer(model, self.rows, retain=True, **self.kw)
            with ambient:
                explicit = _predict_outer(model, self.rows, device="cpu", retain=True, **self.kw)
            self.assertEqual(ref.participants, explicit.participants)
            np.testing.assert_equal(ref.predictions, explicit.predictions)
            for name in ("cuda", "cuda:1", "cpu:0", None, True):
                with self.assertRaises(ValueError):
                    _predict_outer(model, self.rows, device=name, **self.kw)
        for available, count in ((False, 0), (True, 0), (True, 2)):
            with patch("torch.cuda.is_available", return_value=available), \
                    patch("torch.cuda.device_count", return_value=count), self.assertRaises(ValueError):
                _predict_outer(model, self.rows, device="cuda:0", **self.kw)
        with self.assertRaises(ValueError):
            _predict_outer(model.half(), self.rows, **self.kw)
        tensor = torch.ones(2, 1, requires_grad=True)
        self.assertFalse(_cpu_output(tensor, (2, 1), "cpu").requires_grad)
        with self.assertRaises(ValueError):
            _cpu_output(tensor, (2, 1), "cuda:0")

    def test_cuda_control_flow_with_cpu_stand_ins(self):
        # Replace all CUDA discovery, backend state and transfers. The real
        # CPU forward and aggregation paths still run for each architecture.
        original_to = torch.Tensor.to
        moved = []

        def transfer(t, *args, **kwargs):
            if args and isinstance(args[0], str) and args[0] == "cuda:0":
                moved.append(t.shape)
                return t
            return original_to(t, *args, **kwargs)

        def host(t, shape, device):
            self.assertEqual(device, "cuda:0")
            return _cpu_output(t, shape, "cpu")

        def place(model, device):
            self.assertEqual(device, "cuda:0")
            self.assertIsNot(model, original)
            return model

        cuda = SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1), \
                patch("torch.backends.cuda", cuda), \
                patch("torch.backends.cudnn") as cudnn, \
                patch("torch.autocast", return_value=nullcontext()) as amp, \
                patch("torch.get_float32_matmul_precision", return_value="high"), \
                patch("torch.set_float32_matmul_precision") as precision, \
                patch.object(torch.nn.Module, "to", place), patch.object(torch.Tensor, "to", transfer):
            cudnn.enabled, cudnn.allow_tf32 = True, False
            for plan in (SMALL, replace(SMALL, architecture="matched", mode="none"), lstm_plan(SMALL)):
                data = lstm_windows(self.data) if plan.architecture == "lstm" else self.data
                original = frozen(data, plan)
                rows = adapter(data)
                kw = dict(self.kw, plan=plan, settings=data.cfg, retain=True)
                reference = _predict_outer(original, rows, **kw)
                moved.clear()
                with patch("trainers.outer_predict._cpu_output", side_effect=host):
                    got = _predict_outer(original, rows, device="cuda:0", **kw)
                self.assertEqual(sum(shape[0] for shape in moved), len(rows))
                self.assertEqual(reference.report, got.report)
                self.assertEqual(reference.participants, got.participants)
                np.testing.assert_equal(reference.predictions, got.predictions)
                if plan == SMALL:
                    for key in ("low", "high"):
                        np.testing.assert_equal(reference.heads[key], got.heads[key])
                else:
                    self.assertIsNone(got.heads)
            amp.assert_any_call("cuda", enabled=False)
            cudnn.flags.assert_called_with(enabled=True, benchmark=False, deterministic=True,
                                           allow_tf32=False)
            precision.assert_any_call("highest")
            precision.assert_called_with("high")
            precision.reset_mock()
            cuda.matmul.allow_tf32 = True
            with self.assertRaises(ValueError):
                _predict_outer(original, rows, device="cuda:0", **kw)
            precision.assert_called_with("high")

    def test_frozen_linear_and_holdout(self):
        meta = dict(cohorts=self.rows.cohorts, split="a"*64, inputs="b"*64, source="c"*64)
        fitted = Linear(self.train)
        with self.assertRaises(ValueError):
            _predict_linear(fitted, self.rows, source="global")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated.npz"
            digest = freeze_linear(path, fitted, **meta)
            model = load_linear(path, expected_sha256=digest, cfg=CFG, stats=fitted.stats, **meta)
        holdout = adapter(Windows([make("Shanghai_T1DM", "holdout")], self.data.stats))
        with self.assertRaises(ValueError):
            _predict_linear(model, holdout, source="local")
        for rows in (self.rows, holdout):
            reference = model.evaluate(rows.data, batch_size=13)
            support = None
            for source in ("global", "persistence", "local"):
                if source not in reference:
                    continue
                result = _predict_linear(model, rows, source=source, batch_size=13)
                self.assertIsNone(result.predictions)
                self.assertIsNone(result.heads)
                self.assertEqual(result.report, reference[source])
                current = [(r.count, r.origin_fingerprint) for r in result.participants]
                if support is not None:
                    self.assertEqual(current, support)
                support = current
