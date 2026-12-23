"""Generated CPU regression checks for native alarm-loss ablations."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from data.windows import Settings
from trainers.frozen_checkpoint import load_frozen_checkpoint
from trainers.native import Plan, build, evaluate, fit, forward, losses, restore
from trainers.native_metrics import alarm_losses
from trainers.native_pilot import read_state, synthetic
from trainers.native_run import input_digest
from trainers.reconstruction import reconstruction_loss


PLAN = Plan(epochs=8, batch_size=4, learning_rate=.001, token_size=16, encoder_layers=1,
            weight_decay=.0001, batches_per_epoch=2, lr_interval=2)


def original_losses(model, batch, stats, plan):
    """Reference evaluation of all four terms in the original addition order."""
    rec, forecast, high, low = forward(model, batch)
    y = (batch["future"] - stats.mean[0]) / stats.scale[0]
    valid = y.isfinite()

    def alarm(x, high):
        values = alarm_losses(x, batch["future"], high=high)
        return values.sum() / max(1, values.numel())

    return dict(forecast=(forecast[valid] - y[valid]).square().sum() / valid.sum().clamp_min(1),
                hyper=alarm(high, True), hypo=alarm(low, False),
                reconstruction=reconstruction_loss(rec, batch["target"], batch["masked"],
                                                   batch["observed"], mode=plan.mode,
                                                   radius=plan.radius, sigma=plan.sigma))


class NativeLossVariants(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.root = Path(tmp.name)
        self.train, self.val = synthetic(Settings(steps=48, mask_probability=.6), count=16)
        self.kw = dict(expected={"Ohio"}, digest="a"*64, device="cpu", checkpoint_every=2)
        package = patch("trainers.native._package_identity", return_value="b"*64)
        package.start()
        self.addCleanup(package.stop)

    def frozen(self, path, plan):
        return load_frozen_checkpoint(
            path, self.val, plan=plan, package_sha256="b"*64, split="a"*64,
            inputs=input_digest(self.train, self.val), train_windows=len(self.train),
            validation_windows=len(self.val), update=3, best_update=2, expected={"Ohio"})

    def test_same_initialization_and_loss_gradients(self):
        with self.assertRaises(ValueError):
            replace(PLAN, optimize_alarms=0)
        batch = next(iter(DataLoader(self.train, batch_size=8)))
        reference = None
        for mode in ("full", "cgm", "none"):
            for alarms in (True, False):
                with self.subTest(mode=mode, alarms=alarms):
                    plan = replace(PLAN, mode=mode, optimize_alarms=alarms)
                    torch.random.default_generator.manual_seed(31)
                    model = build(self.train, plan)
                    if reference is None:
                        reference = model.state_dict()
                    torch.testing.assert_close(model.state_dict(), reference, atol=0, rtol=0)
                    parts = losses(model, batch, self.train.stats, plan)
                    self.assertEqual(set(parts), {"forecast", "reconstruction"} |
                                     ({"hyper", "hypo"} if alarms else set()))
                    sum(parts.values()).backward()
                    for name in ("hyperglycemia", "hypoglycemia"):
                        head = getattr(model, name + "_projector")
                        for param in head.parameters():
                            if alarms:
                                self.assertGreater(param.grad.abs().sum().item(), 0.)
                            else:
                                self.assertIsNone(param.grad)
                        token = model.encoder_model.categorical_tokens[name + "_token"]
                        self.assertGreater(token.grad.abs().sum().item(), 0.)
                    grad = model.reconstruction_projector.projector.weight.grad
                    self.assertEqual(grad.abs().sum().item() > 0, mode != "none")
                    self.assertGreater(model.forecast_projector.projector.weight.grad.abs().sum(), 0)

    def assert_replay(self, a, b):
        self.assertEqual(a["history"], b["history"])
        self.assertEqual(a["draws"], b["draws"])
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    def test_default_three_steps_and_legacy_resume(self):
        old, new = self.root / "old", self.root / "new"
        with patch("trainers.native.losses", original_losses):
            fit(self.train, self.val, PLAN, old, until_update=3, **self.kw)
        fit(self.train, self.val, PLAN, new, until_update=3, **self.kw)
        state = read_state(old)
        self.assert_replay(state, read_state(new))
        self.assertIsNotNone(state["history"][0]["alarm_bce"])
        for entry in (state["config"], state["best"]):
            for key in ("architecture", "optimize_alarms"):
                entry["plan"].pop(key, None)
        torch.save(state, old / "latest.pt")
        torch.save(state["best"], old / "best.pt")
        self.assertTrue(self.frozen(old, PLAN).optimize_alarms)
        fit(self.train, self.val, PLAN, old, until_update=4, resume=True, **self.kw)
        fit(self.train, self.val, PLAN, new, until_update=4, resume=True, **self.kw)
        self.assert_replay(read_state(old), read_state(new))

    def test_no_alarm_metrics_frozen_and_resume(self):
        plan = replace(PLAN, optimize_alarms=False)
        path = self.root / "paused"
        with patch("trainers.native.alarm_losses", side_effect=AssertionError), \
             patch("trainers.native_metrics.alarm_losses", side_effect=AssertionError):
            fit(self.train, self.val, plan, path, until_update=3, **self.kw)
            for model in (self.frozen(path, plan), restore(path / "best.pt", self.val, "a"*64)):
                self.assertIsNone(evaluate(model, self.val, 4, expected={"Ohio"})["alarm_bce"])
        self.assertNotEqual(plan.objective, PLAN.objective)
        with self.assertRaises(ValueError):
            self.frozen(path, PLAN)
        for other in (PLAN, replace(plan, mode="none")):
            with self.assertRaises(ValueError):
                fit(self.train, self.val, other, path, until_update=5, resume=True, **self.kw)
        fit(self.train, self.val, plan, path, until_update=5, resume=True, **self.kw)
        direct = self.root / "direct"
        fit(self.train, self.val, plan, direct, until_update=5, **self.kw)
        self.assert_replay(read_state(path), read_state(direct))
        self.assertTrue(all(r["alarm_bce"] is None for r in read_state(path)["history"]))

    def test_conflicting_objective_rejected(self):
        path = self.root / "tampered"
        plan = replace(PLAN, optimize_alarms=False)
        fit(self.train, self.val, plan, path, until_update=3, **self.kw)
        state = read_state(path)
        for entry in (state["config"], state["best"]):
            entry["objective"] = PLAN.objective
        torch.save(state, path / "latest.pt")
        torch.save(state["best"], path / "best.pt")
        with self.assertRaises(ValueError):
            self.frozen(path, plan)
        with self.assertRaises(ValueError):
            restore(path / "best.pt", self.val, "a"*64)
        with self.assertRaises(ValueError):
            fit(self.train, self.val, plan, path, until_update=4, resume=True, **self.kw)
