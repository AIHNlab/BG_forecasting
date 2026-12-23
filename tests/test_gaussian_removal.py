"""Controlled CPU check of the detached Gaussian branch, using generated inputs."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from architectures.iTransformerMasked import Model
from data.windows import Settings, UniformWindowSampler
from trainers.native import build, losses
from trainers.native_pilot import PLAN, synthetic


def legacy_model(config):
    del config.gaussian_forecast
    return Model(config)


def adam(model, plan):
    model.mask_token.requires_grad_(False)
    model.missing_token.requires_grad_(False)
    return torch.optim.Adam([
        dict(params=model.encoder_model.parameters(), weight_decay=plan.weight_decay),
        dict(params=[p for name, p in model.named_parameters() if "_projector." in name])
    ], lr=plan.learning_rate)


def compare(plan, settings, steps):
    """Run with dropout enabled, matching common tensors before update one."""
    torch.random.default_generator.manual_seed(plan.seed)
    train, _ = synthetic(settings, count=max(128, steps * plan.batch_size))
    with patch("trainers.native.Model", side_effect=legacy_model):
        legacy = build(train, plan)
    revised = build(train, plan)
    shared = dict(revised.named_parameters())
    old = dict(legacy.named_parameters())
    extra = set(old) - set(shared)
    expected = {f"{head}_projector.projector.{p}"
                for head in ("mean", "variance") for p in ("weight", "bias")}
    if extra != expected or set(shared) - set(old):
        raise AssertionError("Unexpected parameter change")
    original = legacy.state_dict()
    revised.load_state_dict({k: original[k] for k in revised.state_dict()})
    optimizers = [adam(m, plan) for m in (legacy, revised)]
    sampler = UniformWindowSampler(train, seed=plan.seed, draws=steps * plan.batch_size)
    outputs = {}

    def old_outputs(module, inputs, out):
        rec, point, mean, variance, high, low = out
        outputs["gaussian"] = mean, variance
        outputs["legacy"] = rec, point, high, low
        return outputs["legacy"]

    def new_outputs(module, inputs, out):
        outputs["revised"] = out

    legacy.register_forward_hook(old_outputs)
    revised.register_forward_hook(new_outputs)
    for batch in DataLoader(train, batch_size=plan.batch_size, sampler=sampler):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        rng = torch.get_rng_state()
        retained = losses(legacy, batch, train.stats, plan)
        mean, variance = outputs["gaussian"]
        target = (batch["future"] - train.stats.mean[0]) / train.stats.scale[0]
        valid = target.isfinite()
        nll = F.gaussian_nll_loss(mean[valid], target[valid],
                                  variance[valid].clamp_min(1e-6), reduction="sum") / valid.sum()
        if not torch.isfinite(nll):
            raise AssertionError("Invalid legacy loss")
        (sum(retained.values()) + nll).backward()
        if not all(old[k].grad is not None for k in extra):
            raise AssertionError("Missing Gaussian gradients in reference")
        torch.set_rng_state(rng)
        current = losses(revised, batch, train.stats, plan)
        if set(current) != {"forecast", "reconstruction", "hyper", "hypo"}:
            raise AssertionError("Unexpected revised objective")
        sum(current.values()).backward()
        torch.testing.assert_close(outputs["legacy"], outputs["revised"], atol=0, rtol=0)
        torch.testing.assert_close(retained, current, atol=0, rtol=0)
        for k, param in shared.items():
            torch.testing.assert_close(param.grad, old[k].grad, atol=0, rtol=0)
        for optimizer in optimizers:
            optimizer.step()
        for k, param in shared.items():
            torch.testing.assert_close(param, old[k], atol=0, rtol=0)
        outputs.clear()
    return sum(p.numel() for p in revised.parameters()), sum(old[k].numel() for k in extra)


class GaussianRemovalTests(unittest.TestCase):
    def test_matched_updates(self):
        for mode in ("full", "cgm"):
            plan = replace(PLAN, mode=mode, batch_size=4, encoder_layers=1, token_size=16)
            _, removed = compare(plan, Settings(steps=96, mask_probability=.5), steps=5)
            self.assertEqual(removed, 2 * (plan.token_size + 1) * 24)
