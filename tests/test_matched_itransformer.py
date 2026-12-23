"""CPU-only, generated windows in the native batch layout."""
import unittest

import torch
from torch.utils.data import default_collate

from architectures.matched_itransformer import MatchedITransformer


SUPPORT = ("type1", "type2", "female", "male", "pump_unspecified", "injections", "age", "bmi")


class MatchedTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(31)
        self.model = MatchedITransformer(steps=48, support=SUPPORT, width=16, layers=1).eval()
        self.x = torch.randn(3, 48, 3)
        self.x[:, 0] = -9.
        self.x[1, :, 1] = -9.
        self.x[2, 5:10, 0] = -6.
        self.rows = [
            dict(diagnosis_type=d, biological_sex=s, insulin_treatment=i, age=a, bmi=b)
            for d, s, i, a, b in (("type1", "female", "pump_unspecified", 41., 23.),
                                  ("type2", "male", "injections", 58., -1.),
                                  ("unknown_diagnosis_type", "female", "injections", -1., 26.))]
        self.meta = default_collate(self.rows)

    @torch.no_grad()
    def test_batch_permutation_and_independence(self):
        y = self.model(self.x, self.meta)
        self.assertEqual(y.shape, (3, 24))
        order = [2, 0, 1]
        actual = self.model(self.x[order], default_collate([self.rows[i] for i in order]))
        torch.testing.assert_close(actual, y[order])
        for i in order:
            single = self.model(self.x[i:i+1], default_collate([self.rows[i]]))
            torch.testing.assert_close(single, y[i:i+1])

    @torch.no_grad()
    def test_event_channel_order_with_identities(self):
        # Reorder the two event tokens together with their semantic identities.
        expected = self.model(self.x, self.meta)
        ids = self.model.encoder_model.channel_tokens
        ids.copy_(ids[[0, 2, 1]])
        torch.testing.assert_close(self.model(self.x[:, :, [0, 2, 1]], self.meta), expected)

    @torch.no_grad()
    def test_visibility_and_empty_keys(self):
        x = self.x.clone()
        x[:, :, 1:] = -9.
        y = self.model(x, self.meta)
        x[:, :, 1] = float("nan")
        x[:, :, 2] = -6.
        self.model.encoder_model.channel_tokens[1:].add_(100.)
        torch.testing.assert_close(self.model(x, self.meta), y)
        x[:, 1, 0] = 0.
        observed_zero = self.model(x, self.meta)
        x[:, 1, 0] = -9.
        self.assertFalse(torch.allclose(observed_zero, self.model(x, self.meta)))
        self.assertTrue(torch.isfinite(self.model(torch.full_like(x, -9.), None)).all())

    def test_gradient_paths_and_padding(self):
        x = self.x.clone().requires_grad_()
        self.model(x, self.meta).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[(x == -6) | (x == -9)].count_nonzero().item(), 0)
        self.assertTrue((x.grad[0, -1].abs() > 0).all())
        e = self.model.encoder_model
        for param in (e.embed.value_embedding.weight, e.channel_tokens,
                      e.encoder.attn_layers[0].attention.value_projection.weight,
                      e.categorical_tokens["type1"], e.categorical_tokens["female"],
                      e.categorical_tokens["pump_unspecified"],
                      e.numerical_embeddings["age"].weight, e.numerical_embeddings["bmi"].weight,
                      self.model.forecast_projector.weight):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0.)

    @torch.no_grad()
    def test_production_shape_and_budget(self):
        model = MatchedITransformer(steps=2280, support=SUPPORT).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 9_071_896)
        shapes = []
        hook = model.encoder_model.encoder.register_forward_pre_hook(
            lambda module, args: shapes.append(tuple(args[0].shape)))
        self.addCleanup(hook.remove)
        out = model(torch.randn(3, 2280, 3), self.meta)
        self.assertEqual(shapes, [(3, 8, 256)])
        self.assertEqual(out.shape, (3, 24))
        self.assertTrue(out.isfinite().all())
        with self.assertRaises(ValueError):
            model(self.x, self.meta)
