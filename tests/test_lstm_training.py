"""Generated data and CPU-only trainer checks for the opt-in LSTM."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.utils.data import DataLoader

from architectures.native_lstm import NativeLSTM
from data.windows import Settings, UniformWindowSampler
from trainers.native import build, evaluate, fit, forward, losses, lstm_plan, lstm_windows, restore
from trainers.native_pilot import PLAN, read_state, synthetic
from trainers.native_run import input_digest


class LSTMTrainingTests(unittest.TestCase):
    def setUp(self):
        self.original = synthetic(Settings(steps=96, mask_probability=1.), count=13)
        self.train, self.val = map(lstm_windows, self.original)
        self.plan = replace(lstm_plan(PLAN), epochs=2, batch_size=4,
                            batches_per_epoch=3, lr_interval=2)
        self.kw = dict(digest="generated", expected={"Ohio"}, device="cpu")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "lstm"

    def test_isolated_windows_and_sampler(self):
        old, old_val = self.original
        self.assertEqual(input_digest(old, old_val), input_digest(self.train, self.val))
        self.assertIs(old.stats, self.train.stats)
        self.assertIs(self.train.stats, self.val.stats)
        for before, after in zip(self.original, (self.train, self.val)):
            self.assertIsNot(before.series[0], after.series[0])
            self.assertIs(before.series[0].times, after.series[0].times)
            self.assertEqual(before.cfg.mask_probability, 1.)
            self.assertEqual(before.series[0].cfg.mask_probability, 1.)
            self.assertEqual(after.cfg.mask_probability, 0.)
            self.assertEqual(after.cfg, after.series[0].cfg)
        args = dict(draws=24, seed=42)
        sampler = UniformWindowSampler(self.train, **args)
        self.assertEqual(list(sampler), list(UniformWindowSampler(old, **args)))
        self.assertTrue(old[0]["masked"].any())
        for batch in DataLoader(self.train, batch_size=4, sampler=sampler):
            self.assertFalse(batch["masked"].any())
            self.assertFalse((batch["x"] == -6).any())
        self.assertTrue(torch.equal(torch.tensor(old_val[0]["x"]), torch.tensor(self.val[0]["x"])))

    def test_forecast_only(self):
        model = build(self.train, self.plan).eval()
        self.assertIsInstance(model, NativeLSTM)
        batch = next(iter(DataLoader(self.val, batch_size=4)))
        minimal = {"x": batch["x"], "future": batch["future"]}
        rec, pred, high, low = forward(model, minimal)
        self.assertEqual((rec, high, low), (None, None, None))
        self.assertEqual(pred.shape, (4, 24))
        torch.testing.assert_close(pred, model(batch["x"][:, -72:]), atol=0, rtol=0)
        batch["future"][0, 0] = float("nan")
        stats = self.train.stats
        target = (batch["future"] - stats.mean[0]) / stats.scale[0]
        parts = losses(model, minimal, stats, self.plan)
        self.assertEqual(set(parts), {"forecast"})
        torch.testing.assert_close(parts["forecast"], (pred - target).square().nanmean())
        with self.assertRaises(ValueError):
            evaluate(model, self.original[1], 4, expected={"Ohio"})

    def test_guards(self):
        for change in (dict(include_metadata=True), dict(channel_tokens=True),
                       dict(mode="full"), dict(batch_size=1)):
            with self.assertRaises(ValueError):
                replace(self.plan, **change)
        short, _ = synthetic(Settings(steps=48, mask_probability=0.), count=8)
        with self.assertRaises(ValueError):
            build(short, self.plan)
        for train, val, plan in ((*self.original, self.plan), (self.train, self.val, PLAN),
                                 (self.train, self.original[1], self.plan)):
            with self.assertRaises(ValueError):
                fit(train, val, plan, self.path, **self.kw)
        self.assertFalse(self.path.exists())

    def test_fit_resume_restore_and_adam(self):
        reference = self.path.parent / "reference"
        fit(self.train, self.val, self.plan, self.path, until_update=4, **self.kw)
        with self.assertRaises(ValueError):
            fit(self.train, self.val, replace(self.plan, learning_rate=.002),
                self.path, resume=True, **self.kw)
        model, history = fit(self.train, self.val, self.plan, self.path, resume=True, **self.kw)
        _, full = fit(self.train, self.val, self.plan, reference, **self.kw)
        self.assertEqual(history, full)
        self.assertTrue(all(row["alarm_bce"] is None for row in history))
        state, original = read_state(self.path), read_state(reference)
        self.assertEqual(state["config"]["plan"], asdict(self.plan))
        self.assertEqual(state["config"]["settings"]["mask_probability"], 0.)
        self.assertEqual(state["config"]["objective"], "point-only-v1")
        self.assertEqual(state["draws"], 24)
        self.assertIsNone(state["scheduler"])
        group, = state["optimizer"]["param_groups"]
        self.assertEqual((group["lr"], group["weight_decay"]), (.001, 0.))
        self.assertEqual(len(state["optimizer"]["state"]), len(list(model.parameters())))
        self.assertTrue(all(set(p["components"]) == {"forecast"} for p in state["performance"]))
        for key in ("model", "optimizer"):
            torch.testing.assert_close(state[key], original[key], rtol=0, atol=0)
        best = restore(self.path / "best.pt", self.val, "generated")
        self.assertIsInstance(best, NativeLSTM)
        report = evaluate(best, self.val, 4, expected={"Ohio"})
        self.assertEqual(report["score"], min(row["score"] for row in history))
        with self.assertRaises(ValueError):
            restore(self.path / "best.pt", self.original[1], "generated")
