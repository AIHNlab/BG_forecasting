"""Synthetic CPU regression for optional TimeXer training."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from data.windows import Settings
from trainers import native
from trainers.native_pilot import PLAN, read_state, synthetic
from trainers.native_run import random_state, restore_random


SMALL = native.timexer_plan(replace(PLAN, batch_size=3, epochs=10, batches_per_epoch=2,
                                   token_size=16, encoder_layers=1, lr_interval=1))


class TimeXerTrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_random, random_state())
        torch.random.default_generator.manual_seed(42)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train, self.val = synthetic(Settings(steps=72, mask_probability=.3), count=7)
        self.kw = dict(digest="synthetic", expected={"Ohio"}, device="cpu", checkpoint_every=1)

    def test_plan_and_legacy_defaults(self):
        plan = native.timexer_plan(PLAN)
        self.assertEqual(asdict(plan), dict(asdict(PLAN), architecture="timexer", mode="none",
                                            optimize_alarms=False))
        self.assertEqual(plan.objective, "point-only-v1")
        for invalid in (dict(mode="full"), dict(mode="cgm"), dict(optimize_alarms=True),
                        dict(include_metadata=False), dict(channel_tokens=False),
                        dict(ablation="no_missing_token"), dict(ablation="context_1d")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(plan, **invalid)
        legacy = asdict(PLAN)
        for key in ("architecture", "optimize_alarms", "ablation"):
            legacy.pop(key)
        self.assertEqual(native.checkpoint_plan(legacy), asdict(PLAN))

    def test_optional_import_is_not_needed_by_historical_paths(self):
        matched = replace(SMALL, architecture="matched", optimize_alarms=True)
        full = replace(matched, architecture="native", mode="full")
        with patch.dict(sys.modules, {"architectures.timexer": None}):
            for plan in (full, replace(full, mode="cgm"), matched, native.lstm_plan(full)):
                data = native.lstm_windows(self.val) if plan.architecture == "lstm" else self.val
                batch = next(iter(DataLoader(data, batch_size=2)))
                model = native.build(data, plan).eval()
                self.assertEqual(native.forward(model, batch)[1].shape, (2, 24))

    def test_only_history_and_metadata_and_finite_target_mse(self):
        from architectures.timexer import TimeXer
        model = native.build(self.train, SMALL).eval()
        self.assertIsInstance(model, TimeXer)
        self.assertFalse(getattr(model, "optimize_alarms", False))
        batch = next(iter(DataLoader(self.train, batch_size=3)))
        self.assertTrue((batch["x"] == -6.).any())
        # No future targets or reconstruction labels available on this call.
        inputs = {k: batch[k] for k in ("x", "metadata")}
        rec, pred, high, low = native.forward(model, inputs)
        self.assertEqual((rec, high, low), (None, None, None))
        self.assertEqual(pred.shape, (3, 24))
        batch["future"][0, :2] = torch.tensor([float("nan"), float("inf")])
        batch["target"].fill_(999.)
        torch.testing.assert_close(native.forward(model, batch)[1], pred, rtol=0, atol=0)
        stats = self.train.stats
        y = (batch["future"] - stats.mean[0]) / stats.scale[0]
        keep = y.isfinite()
        with patch.object(native, "alarm_losses", side_effect=AssertionError), \
             patch.object(native, "reconstruction_loss", side_effect=AssertionError):
            parts = native.losses(model, batch, stats, SMALL)
            self.assertEqual(set(parts), {"forecast"})
            torch.testing.assert_close(parts["forecast"], (pred[keep] - y[keep]).square().mean())
            batch["future"].fill_(float("nan"))
            zero = native.losses(model, batch, stats, SMALL)["forecast"]
            self.assertEqual(zero.item(), 0.)
            zero.backward()

    def test_nonfinite_prediction_rejected_even_with_missing_label(self):
        model = native.build(self.train, SMALL).eval()
        batch = next(iter(DataLoader(self.train, batch_size=2)))
        batch["future"].fill_(float("nan"))
        with torch.no_grad():
            for p in model.forecast_projector.parameters():
                p.fill_(float("nan"))
            with self.assertRaises(ValueError):
                native.losses(model, batch, self.train.stats, SMALL)

    def test_validation_tail_and_physical_units(self):
        model = native.build(self.val, SMALL).eval()
        direct = []
        with torch.no_grad():
            for b in DataLoader(self.val, batch_size=3):
                direct.append(model(b["x"], b["metadata"]))
        pred = torch.cat(direct) * self.val.stats.scale[0] + self.val.stats.mean[0]
        truth = next(iter(DataLoader(self.val, batch_size=len(self.val))))["future"]
        errors = (pred.double() - truth.double())[:, [5, 11, 23]]
        sizes = []
        hook = model.register_forward_hook(lambda m, args, y: sizes.append(len(y)))
        try:
            report = native.evaluate(model, self.val, 3, expected={"Ohio"})
        finally:
            hook.remove()
        self.assertEqual(sizes, [3, 3, 1])
        self.assertEqual(report["cohorts"]["Ohio"]["windows"], [7, 7, 7])
        self.assertIsNone(report["alarm_bce"])
        torch.testing.assert_close(torch.tensor(report["rmse"], dtype=torch.float64),
                                   errors.square().mean(0).sqrt())

    def test_draw_and_mask_order_matches_matched(self):
        def trace(plan, name):
            batches = []
            forward = native.forward

            def observe(model, batch):
                if model.training:
                    batches.append(tuple(batch[k].clone() for k in ("origin", "x", "masked")))
                return forward(model, batch)

            with patch.object(native, "forward", side_effect=observe):
                native.fit(self.train, self.val, plan, self.root / name, until_update=4, **self.kw)
            self.assertEqual(len(batches), 4)
            return batches

        matched = replace(SMALL, architecture="matched", optimize_alarms=True)
        torch.testing.assert_close(trace(SMALL, "tx"), trace(matched, "matched"), rtol=0, atol=0)

    def test_pause_resume_selection_and_adam(self):
        path = self.root / "paused"
        initial, modules = {}, []
        build = native.build

        def capture(data, plan):
            model = build(data, plan)
            if not initial:
                initial.update({p: p.detach().clone() for p in model.parameters()})
                modules.extend((model.encoder_model, model.forecast_projector))
            return model

        with patch.object(native, "build", side_effect=capture), \
             patch.object(torch.optim, "Adam", wraps=torch.optim.Adam) as adam:
            native.fit(self.train, self.val, SMALL, path, until_update=3, **self.kw)
        groups = adam.call_args.args[0]
        self.assertEqual([g["weight_decay"] for g in groups], [SMALL.weight_decay, 0])
        for g, module in zip(groups, modules, strict=True):
            params = g["params"]
            self.assertEqual(list(map(id, params)), list(map(id, module.parameters())))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in params))
            self.assertTrue(any(not torch.equal(initial[p], p) for p in params))
        self.assertEqual({p for g in groups for p in g["params"]}, set(initial))
        self.assertEqual(read_state(path)["status"], "paused")
        other = replace(SMALL, architecture="matched")
        with self.assertRaises(ValueError):
            native.fit(self.train, self.val, other, path, until_update=4, resume=True, **self.kw)
        _, history = native.fit(self.train, self.val, SMALL, path, until_update=4, resume=True, **self.kw)
        direct = self.root / "direct"
        _, baseline = native.fit(self.train, self.val, SMALL, direct, until_update=4, **self.kw)
        self.assertEqual(history, baseline)
        self.assertEqual([x["update"] for x in history], [2, 4])
        self.assertTrue(all(x["alarm_bce"] is None for x in history))
        state, reference = read_state(path), read_state(direct)
        self.assertEqual(state["config"]["plan"], asdict(SMALL))
        self.assertEqual(state["draws"], 12)
        self.assertTrue(all(set(r["components"]) == {"forecast"} for r in state["performance"]))
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(state[key], reference[key], rtol=0, atol=0)
        self.assertTrue(torch.equal(state["rng"]["torch"], reference["rng"]["torch"]))
        for key in ("numpy", "python", "cuda"):
            self.assertEqual(state["rng"][key], reference["rng"][key])
        best = native.restore(path / "best.pt", self.val, "synthetic")
        report = native.evaluate(best, self.val, SMALL.batch_size, expected={"Ohio"})
        self.assertIsNone(report["alarm_bce"])
        self.assertEqual(report["score"], min(row["score"] for row in history))
