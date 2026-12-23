"""Independent CPU-only regression checks for the matched point comparator."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from data.windows import Settings
from trainers.native import build, fit, forward
from trainers.native_pilot import PLAN, synthetic


class MatchedAudit(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(42)
        self.plan = replace(PLAN, architecture="matched", mode="none",
                            token_size=16, encoder_layers=2, batch_size=4)
        self.train, self.val = synthetic(Settings(steps=48), count=32)
        self.model = build(self.train, self.plan).eval()

    def test_attention_keys_and_gradients_in_every_layer(self):
        x = torch.randn(3, 48, 3)
        x[:, :, 1] = -9.
        x[1, :, 1] = -6.
        x[2, :, 1] = torch.nan
        x[:, :24, 2] = -6.
        x[0, 24:, 2] = -9.
        x[2, 24:, 2] = -6.
        x[1, 24:, 2] = 0.  # visible standardized zeros
        x.requires_grad_()
        encoder = self.model.encoder_model
        attention = []
        for layer in encoder.encoder.attn_layers:
            hook = layer.attention.inner_attention.register_forward_hook(
                lambda module, args, output: attention.append(output[1].detach()))
            self.addCleanup(hook.remove)
        output = self.model(x, None)
        self.assertEqual(len(attention), self.plan.encoder_layers)
        for weights in attention:
            self.assertEqual(weights.shape, (3, 8, 8, 8))
            self.assertTrue((weights[:, :, :, 1] == 0).all())
            self.assertTrue((weights[[0, 2], :, :, 2] == 0).all())
            self.assertTrue((weights[1, :, :, 2] > 0).all())
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        output.square().sum().backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertEqual(x.grad[:, :, 1].count_nonzero().item(), 0)
        self.assertEqual(x.grad[:, :24, 2].count_nonzero().item(), 0)
        self.assertGreater(x.grad[1, 24:, 2].abs().sum().item(), 0)
        ids = encoder.channel_tokens.grad
        self.assertEqual(ids[1].count_nonzero().item(), 0)
        self.assertGreater(ids[2].abs().sum().item(), 0)

    def test_absent_cgm_is_still_a_query(self):
        x = torch.randn(2, 48, 3)
        x[:, :, 0] = -6.
        x.requires_grad_()
        y = self.model(x, None)
        self.assertTrue(y.isfinite().all())
        y.square().mean().backward()
        self.assertEqual(x.grad[:, :, 0].count_nonzero().item(), 0)
        self.assertGreater(self.model.encoder_model.channel_tokens.grad[0].abs().sum().item(), 0)

    @torch.no_grad()
    def test_mixed_availability_batch_independence(self):
        x = torch.randn(4, 48, 3)
        x[0, :, 1:] = -9.
        x[1, :, 1:] = -6.
        x[2, :, 0] = -6.
        x[3, :, :] = float("nan")
        def predict(values):
            return forward(self.model, dict(x=values, metadata=None))[1]
        y = predict(x)
        self.assertTrue(y.isfinite().all())
        torch.testing.assert_close(y, torch.cat([predict(row[None]) for row in x]))
        torch.testing.assert_close(y.flip(0), predict(x.flip(0)))
        other = x.clone()
        other[1:] = torch.randn_like(other[1:]) * 100.
        torch.testing.assert_close(y[0], predict(other)[0])

    def test_actual_fit_updates_without_weight_decay(self):
        # A step counter or a weight-decay change is insufficient evidence.
        plan = replace(self.plan, weight_decay=0.)
        torch.random.default_generator.manual_seed(plan.seed)
        before = build(self.train, plan).state_dict()
        with TemporaryDirectory() as tmp:
            arm = Path(tmp) / "arm"
            fit(self.train, self.val, plan, arm, until_update=3,
                digest="synthetic", expected={"Ohio"}, device="cpu")
            state = torch.load(arm / "latest.pt", weights_only=True, map_location="cpu")
        self.assertEqual(state["update"], 3)
        self.assertEqual(state["draws"], 12)
        self.assertEqual(state["performance"][-1]["next_lr"], 1e-7)
        for key in ("encoder_model.embed.value_embedding.weight",
                    "encoder_model.encoder.attn_layers.0.attention.value_projection.weight",
                    "encoder_model.channel_tokens", "encoder_model.numerical_embeddings.age.weight",
                    "forecast_projector.weight"):
            with self.subTest(key=key):
                change = state["model"][key] - before[key]
                self.assertTrue(change.isfinite().all())
                self.assertGreater(change.abs().max().item(), 0.)
