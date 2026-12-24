"""Check paired native training at actual forward calls on generated CPU data."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from data.windows import Settings
from train_control import control_plan
from trainers import native
from trainers.native_pilot import PLAN, read_state, synthetic
from trainers.native_run import random_state, restore_random


class ControlStreams(unittest.TestCase):
    def test_component_streams_across_validation_and_pool_wrap(self):
        self.addCleanup(restore_random, random_state())
        train, val = synthetic(Settings(steps=312, mask_probability=.3), count=7)
        original = native.losses

        def run(plan):
            plan = replace(plan, batch_size=3, epochs=10, batches_per_epoch=2,
                           lr_interval=2, token_size=16, encoder_layers=1)
            stream, initial = [], {}

            def trace(model, batch, stats, active):
                if not initial:
                    initial.update({k: p.detach().clone() for k, p in model.named_parameters()})
                before = torch.get_rng_state()
                parts = original(model, batch, stats, active)
                after = torch.get_rng_state()
                self.assertFalse(torch.equal(before, after))
                stream.append((batch["origin"], batch["masked"], batch["x"], before, after))
                return parts

            with TemporaryDirectory() as tmp, patch.object(native, "losses", side_effect=trace):
                path = Path(tmp) / "arm"
                native.fit(train, val, plan, path, until_update=3, expected={"Ohio"},
                           digest="generated", device="cpu")
                state = read_state(path)
            self.assertEqual(len(stream), 3)
            return initial, stream, state["optimizer"]["param_groups"], state["scheduler"]

        baseline = run(PLAN)
        zeroed = {"no_missing_token": "missing_token",
                  "no_channel_embedding": "encoder_model.channel_tokens"}
        for arm in ("no_diagnosis_treatment", "no_metadata", *zeroed, "context_1d", "none"):
            with self.subTest(arm=arm):
                # Unablated full and CGM seed 42 are reserved for the primary CLI.
                plan = control_plan("full", "on", 42, arm) if arm != "none" else replace(PLAN, mode="cgm")
                initial, *stream = run(plan)
                expected = baseline[0].copy()
                if arm in zeroed:
                    key = zeroed[arm]
                    expected[key] = torch.zeros_like(expected[key])
                torch.testing.assert_close(initial, expected, rtol=0, atol=0)
                torch.testing.assert_close(stream[0], baseline[1], rtol=0, atol=0)
                self.assertEqual(stream[1:], list(baseline[2:]))
