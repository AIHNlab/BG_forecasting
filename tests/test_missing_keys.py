"""A missing-key vector and the deliberate mask token have different paths."""
from copy import deepcopy
from dataclasses import replace
import unittest

import torch
from torch.utils.data import default_collate

from data.windows import Settings
from trainers.native import build, forward, losses
from trainers.native_pilot import PLAN, synthetic


class MissingKeyTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)
        self.train, val = synthetic(Settings(steps=96, mask_probability=.3), count=30)
        self.batch = default_collate([self.train[i] for i in range(8)])
        # Create an additional structurally empty channel patch separately
        # from the random masks. This patch supplies no targets.
        b = self.batch
        b["x"][:, :24, 1] = -9.
        b["observed"][:, :24, 1] = False
        b["masked"][:, :24, 1] = False
        b["x"][:, 48:72, 0] = -6.
        b["masked"][:, 48:72, 0] = True
        self.plan = replace(PLAN, token_size=16, encoder_layers=3)
        self.model = build(self.train, self.plan)
        self.other = deepcopy(self.model)
        self.other.missing_token.requires_grad_(False).zero_()

    def test_historical_keys_excluded_but_clinical_and_task_rows_unrestricted(self):
        # Check each attention layer, not just the historical submatrix.
        self.model.eval()
        attention = []
        for layer in self.model.encoder_model.encoder.attn_layers:
            layer.attention.inner_attention.register_forward_hook(
                lambda _module, args, result: attention.append((args[-1].mask, result[1].detach())))
        with torch.no_grad():
            a = forward(self.model, self.batch)
            b = forward(self.other.eval(), self.batch)
        self.assertEqual(len(attention), self.plan.encoder_layers)
        for forbidden, matrix in attention:
            self.assertEqual(tuple(matrix.shape[-2:]), (20,20))
            # Four patches per channel, so patch four is the first bolus patch.
            self.assertTrue(forbidden[:, :, :-8, 4].all())
            self.assertFalse(forbidden[:, :, -8:, 4].any())
            self.assertFalse(matrix[:, :, :-8, 4].any())
            # A permitted entry can numerically underflow to zero in one head.
            self.assertTrue((matrix[:, :, -8:, 4] > 0).any(dim=1).all())
            self.assertFalse(forbidden[:, :, :, 2].any())
        for i in (1,2,3):
            self.assertFalse(torch.equal(a[i], b[i]))

    def test_blocking_empty_keys_for_every_query_removes_the_effect(self):
        def block_all_queries(module,args,kwargs):
            keymask = kwargs["attn_mask"]
            keymask._mask = keymask.mask[:, :, :1, :].expand_as(keymask.mask)
        with torch.no_grad():
            for m in (self.model,self.other):
                m.encoder_model.encoder.register_forward_pre_hook(block_all_queries,with_kwargs=True)
            a = forward(self.model.eval(), self.batch)
            b = forward(self.other.eval(), self.batch)
            for i in (1,2,3):
                self.assertTrue(torch.equal(a[i], b[i]))
            # Reconstruction of an excluded query is not scored and may differ.
            self.assertFalse(torch.equal(a[0][:,:24,1], b[0][:,:24,1]))

    def test_fixed_vectors_can_influence_loss_without_being_optimized(self):
        state = torch.get_rng_state()
        a = losses(self.model.train(), self.batch, self.train.stats, self.plan)
        sum(a.values()).backward()
        torch.set_rng_state(state)
        b = losses(self.other.train(), self.batch, self.train.stats, self.plan)
        self.assertFalse(torch.equal(a["forecast"], b["forecast"]))
        # Temporarily unfrozen by build() to measure influence, unlike fit().
        self.assertGreater(self.model.missing_token.grad.count_nonzero(), 0)
        self.assertGreater(self.model.mask_token.grad.count_nonzero(), 0)
