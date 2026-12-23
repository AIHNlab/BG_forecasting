"""Synthetic CPU checks for opt-in matched iTransformer training."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from architectures.matched_itransformer import MatchedITransformer
from data.windows import Settings
from trainers.native import Plan, build, evaluate, fit, losses, restore
from trainers.native_pilot import synthetic


MATCHED = Plan(epochs=2, batch_size=4, learning_rate=.001, token_size=16,
               encoder_layers=1, weight_decay=.01, batches_per_epoch=3,
               lr_interval=2, mode="none", architecture="matched")


def load(path):
    return torch.load(path / "latest.pt", map_location="cpu", weights_only=True)


class MatchedTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "arm"
        self.train, self.val = synthetic(Settings(steps=48, mask_probability=.6), count=16)
        self.kw = dict(digest="generated", expected={"Ohio"}, device="cpu")

    def test_opt_in_contract(self):
        for change in (dict(architecture="other"), dict(mode="full"), dict(mode="cgm"),
                       dict(include_metadata=False), dict(channel_tokens=False)):
            with self.assertRaises(ValueError):
                replace(MATCHED, **change)

    def test_masked_inputs_and_point_loss(self):
        batch = next(iter(DataLoader(self.train, batch_size=4)))
        self.assertTrue((batch["x"] == -6).any())
        batch["future"][0, 0] = float("nan")
        model = build(self.train, MATCHED).eval()
        self.assertIsInstance(model, MatchedITransformer)
        pred = model(batch["x"], batch["metadata"])
        stats = self.train.stats
        target = (batch["future"] - stats.mean[0]) / stats.scale[0]
        with patch("trainers.native.alarm_losses", side_effect=AssertionError), \
             patch("trainers.native.reconstruction_loss", side_effect=AssertionError):
            parts = losses(model, batch, stats, MATCHED)
        self.assertEqual(set(parts), {"forecast"})
        torch.testing.assert_close(parts["forecast"], (pred - target).square().nanmean())
        batch["future"].fill_(float("nan"))
        zero = losses(model, batch, stats, MATCHED)["forecast"]
        self.assertEqual(zero.item(), 0.)
        zero.backward()

    def test_optimizer_resume_and_restore(self):
        reference = self.path.parent / "reference"
        adam = torch.optim.Adam
        with patch("trainers.native.torch.optim.Adam", wraps=adam) as optimizer:
            fit(self.train, self.val, MATCHED, self.path, until_update=4, **self.kw)
        groups = optimizer.call_args.args[0]
        self.assertEqual(groups[0]["weight_decay"], MATCHED.weight_decay)
        self.assertEqual(groups[1]["weight_decay"], 0)
        model = build(self.train, MATCHED)
        for group, module in zip(groups, (model.encoder_model, model.forecast_projector)):
            params = group["params"]
            self.assertEqual([p.shape for p in params], [p.shape for p in module.parameters()])
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in params))
        actual = [p for group in groups for p in group["params"]]
        self.assertEqual(len(set(actual)), len(list(model.parameters())))
        with self.assertRaises(ValueError):
            fit(self.train, self.val, replace(MATCHED, architecture="native"),
                self.path, resume=True, **self.kw)
        _, history = fit(self.train, self.val, MATCHED, self.path, resume=True, **self.kw)
        _, baseline = fit(self.train, self.val, MATCHED, reference, **self.kw)
        self.assertEqual(history, baseline)
        state, original = load(self.path), load(reference)
        self.assertEqual(state["draws"], MATCHED.max_updates * MATCHED.batch_size)
        self.assertTrue(all(set(r["components"]) == {"forecast"} for r in state["performance"]))
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(state[key], original[key], atol=0, rtol=0)
        best = restore(self.path / "best.pt", self.val, "generated")
        self.assertIsInstance(best, MatchedITransformer)
        result = evaluate(best, self.val, MATCHED.batch_size, expected={"Ohio"})
        self.assertIsNone(result["alarm_bce"])
        self.assertEqual(result["score"], min(row["score"] for row in history))

    def test_legacy_native_plan(self):
        plan = replace(MATCHED, architecture="native", mode="full")
        fit(self.train, self.val, plan, self.path, until_update=3, **self.kw)
        state = load(self.path)
        for entry in (state["config"], state["best"]):
            entry["plan"].pop("architecture", None)
        torch.save(state, self.path / "latest.pt")
        torch.save(state["best"], self.path / "best.pt")
        best = restore(self.path / "best.pt", self.val, "generated")
        self.assertNotIsInstance(best, MatchedITransformer)
        fit(self.train, self.val, plan, self.path, resume=True, **self.kw)
        self.assertEqual(load(self.path)["config"]["plan"]["architecture"], "native")
