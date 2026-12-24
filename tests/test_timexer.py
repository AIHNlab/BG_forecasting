"""Synthetic CPU checks for the history-only TimeXer adapter."""
import unittest

import torch
from torch.utils.data import default_collate

from architectures.timexer import TimeXer


SUPPORT = ("diabetes_unspecified", "pump_unspecified", "male", "unknown_age", "bmi")


class TimeXerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(26)
        self.model = TimeXer(steps=12, support=SUPPORT, width=16, layers=2, patch=4).eval()
        self.e = self.model.encoder_model
        self.x = torch.randn(3, 12, 3)
        self.rows = [dict(diagnosis_type="type1", insulin_treatment="open_loop",
                          biological_sex="male", age=40., bmi=b) for b in (22., -1., 28.)]
        self.meta = default_collate(self.rows)

    @torch.no_grad()
    def test_order_masks_global_query_and_flatten(self):
        x = torch.arange(36.).reshape(1, 12, 3)
        x[:, :4, 0] = -9
        x[:, :, 2] = -6
        calls = {}
        def capture(name):
            def hook(module, args, kwargs):
                calls[name] = (args, kwargs)
            return hook
        for name, module in (("patch", self.e.patch_projection),
                             ("events", self.e.embed.value_embedding),
                             ("self", self.e.encoder[0].self_attention),
                             ("cross", self.e.encoder[0].cross_attention),
                             ("head", self.model.forecast_projector[1])):
            self.addCleanup(module.register_forward_pre_hook(capture(name), with_kwargs=True).remove)
        self.model(x, None)
        patch = calls["patch"][0][0]
        self.assertEqual(patch[0, 0].tolist(), [0.]*8)
        self.assertEqual(patch[0, 1].tolist(), [12., 15., 18., 21.] + [1.]*4)
        events = calls["events"][0][0]
        torch.testing.assert_close(events[0, 0, :12], x[0, :, 1])
        self.assertEqual(events[0, 1].count_nonzero(), 0)
        self.assertEqual(calls["self"][1]["key_padding_mask"].tolist(), [[True, False, False, False]])
        self.assertEqual(calls["cross"][1]["key_padding_mask"].tolist(), [[False, True]+[False]*5])
        q, k, v = calls["cross"][0]
        self.assertEqual(q.shape, (1, 1, 16))
        self.assertEqual(k.shape, (1, 7, 16))
        self.assertIs(k, v)
        encoded = self.e(x, None)
        torch.testing.assert_close(calls["head"][0][0], encoded.transpose(1, 2).flatten(1))

    @torch.no_grad()
    def test_channel_identities(self):
        y = self.model(self.x, self.meta)
        reverse = self.x[:, :, [0, 2, 1]]
        delta = (self.model(reverse, self.meta) - y).abs().amax(dim=1)
        self.assertTrue((delta > 1e-5).all(), delta)
        ids = self.e.channel_tokens
        ids.copy_(ids.flip(0))
        torch.testing.assert_close(self.model(reverse, self.meta), y)

    @torch.no_grad()
    def test_missing_visibility_and_fully_empty_keys(self):
        x = self.x.clone()
        x[:, :4, 0] = -9
        x[:, :, 1] = -9
        y = self.model(x, None)
        self.e.channel_tokens[0].add_(100.)
        for sentinel in (-6., float("nan"), float("inf"), -float("inf")):
            x[:, :4, 0] = sentinel
            x[:, :, 1] = sentinel
            torch.testing.assert_close(self.model(x, None), y)
        x[:, 0, 0] = 0.
        self.assertFalse(torch.allclose(self.model(x, None), y))
        blank = torch.full_like(x, -6.)
        self.assertTrue(torch.isfinite(self.model(blank, None)).all())

    @torch.no_grad()
    def test_masked_key_value_intervention(self):
        # Change a single key and value without modifying queries or residuals.
        # The same intervention must matter once the slot becomes observable.
        for name in ("self_attention", "cross_attention"):
            x = self.x.clone()
            if name == "self_attention":
                x[:, :4, 0] = -9.
            else:
                x[:, :, 1] = -6.
            # Clone in both passes so PyTorch uses the same attention kernel.
            perturb = False

            def intervene(module, args):
                q, k, v = args
                changed = k.clone()
                if perturb:
                    changed[:, 0, :] = torch.linspace(-5., 5., k.size(-1))
                return q, changed, changed

            hooks = [getattr(layer, name).register_forward_pre_hook(intervene)
                     for layer in self.e.encoder]
            try:
                blank = self.model(x, self.meta)
                present = self.model(self.x, self.meta)
                perturb = True
                torch.testing.assert_close(self.model(x, self.meta), blank, atol=0, rtol=0)
                self.assertFalse(torch.allclose(self.model(self.x, self.meta), present))
            finally:
                for hook in hooks:
                    hook.remove()

    @torch.no_grad()
    def test_empty_patch_as_query_cannot_affect_other_tokens(self):
        x = self.x.clone()
        x[:, :4, 0] = -9.
        original = self.e(x, self.meta)
        self.e.positional_encoding.pe[:, 0, 0] += 25.
        changed = self.e(x, self.meta)
        self.assertFalse(torch.allclose(original[:, 0], changed[:, 0]))
        torch.testing.assert_close(original[:, 1:], changed[:, 1:], atol=0, rtol=0)

    @torch.no_grad()
    def test_zero_hidden_and_missing_projection_policy(self):
        patches, events = [], []
        for layer, seen in ((self.e.patch_projection, patches),
                            (self.e.embed.value_embedding, events)):
            self.addCleanup(layer.register_forward_pre_hook(
                lambda module, args, seen=seen: seen.append(args[0].clone())).remove)
        x = torch.zeros_like(self.x)
        x[1] = -6.
        x[2] = -9.
        y = self.model(x, None)
        for projection, length in ((patches[0], 4), (events[0], 12)):
            self.assertEqual(projection[:, :, :length].count_nonzero(), 0)
            self.assertTrue((projection[0, :, length:] == 1).all())
            self.assertEqual(projection[1:].count_nonzero(), 0)
        self.assertTrue(y.isfinite().all())
        torch.testing.assert_close(y[1], y[2])
        self.assertFalse(torch.allclose(y[0], y[1]))

    @torch.no_grad()
    def test_ordered_tail_batches(self):
        order = [0, 1, 2, 1, 0, 2, 0]
        x = self.x[order]
        rows = [self.rows[i] for i in order]
        expected = self.model(x, default_collate(rows))
        for size in (1, 3, 4, 7, 8):
            parts = [self.model(x[i:i+size], default_collate(rows[i:i+size]))
                     for i in range(0, len(rows), size)]
            torch.testing.assert_close(torch.cat(parts), expected)

    def test_train_readout_is_direct_linear_for_fixed_features(self):
        head = self.model.train().forecast_projector
        features = torch.randn(3, 4, 16).transpose(1, 2)
        linear = head[1]
        expected = torch.nn.functional.linear(features.flatten(1), linear.weight, linear.bias)
        rng = torch.get_rng_state()
        for _ in range(2):
            torch.testing.assert_close(head(features), expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_gradients_and_groups(self):
        x = self.x.clone()
        x[0, :3, 0] = -9.
        x[1, :, 1] = -6.
        x[2, 1, 2] = float("nan")
        x.requires_grad_()
        self.model.train()(x, self.meta).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[(x == -9) | (x == -6) | ~x.isfinite()].count_nonzero(), 0)
        self.assertTrue((x.grad.abs().sum((0, 1)) > 0).all())
        head = set(self.model.forecast_projector.parameters())
        encoder = set(self.e.parameters())
        self.assertFalse(head & encoder)
        self.assertEqual(head | encoder, set(self.model.parameters()))
        for name, p in self.model.named_parameters():
            if ".categorical_tokens." in name and name.split(".")[-1] not in SUPPORT:
                continue
            if ".numerical_embeddings.age." in name:
                continue
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)

    @torch.no_grad()
    def test_support_and_batch_permutation(self):
        y = self.model(self.x, self.meta)
        order = [2, 0, 1]
        meta = default_collate([dict(self.rows[i], diagnosis_type="diabetes_unspecified",
                                     insulin_treatment="pump_unspecified", age=-1.) for i in order])
        torch.testing.assert_close(self.model(self.x[order], meta), y[order])
        torch.testing.assert_close(self.model(self.x[:1], default_collate(self.rows[:1])), y[:1])
        self.assertEqual(self.e.embed_metadata(None, 3)[:, :3].count_nonzero(), 0)

    def test_history_only(self):
        with self.assertRaises(TypeError):
            self.model(self.x, None, torch.zeros(3, 24))
        for x in (self.x[:, :-1], self.x[:, :, :2], self.x.long(), torch.cat((self.x, self.x), 1)):
            with self.assertRaises(ValueError):
                self.model(x, None)
        for kw in (dict(steps=25), dict(width=17), dict(patch=0), dict(layers=0), dict(support=None)):
            with self.assertRaises(ValueError):
                TimeXer(**dict(dict(steps=48, support=SUPPORT), **kw))

    @torch.no_grad()
    def test_canonical(self):
        model = TimeXer(steps=2280, support=SUPPORT).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11249944)
        self.assertEqual(len(model.encoder_model.encoder), 6)
        shapes = []
        self.addCleanup(model.encoder_model.register_forward_hook(
            lambda module, args, output: shapes.append(tuple(output.shape))).remove)
        y = model(torch.randn(1, 2280, 3), None)
        self.assertEqual(shapes, [(1, 96, 256)])
        self.assertEqual(y.shape, (1, 24))
        self.assertTrue(y.isfinite().all())


if __name__ == "__main__":
    unittest.main()
