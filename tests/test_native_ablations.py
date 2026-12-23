"""Generated CPU checks at the actual encoder boundary and checkpoint paths."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from data.windows import Settings
from trainers.frozen_checkpoint import load_frozen_checkpoint
from trainers.native import Plan, build, fit, forward, lstm_plan, restore
from trainers.native_pilot import read_state, synthetic
from trainers.native_run import input_digest


PLAN = Plan(epochs=8, batch_size=4, learning_rate=.001, token_size=16, encoder_layers=1,
            weight_decay=.0001, batches_per_epoch=2, lr_interval=2)
ZERO = {"no_channel_embedding": "encoder_model.channel_tokens", "no_missing_token": "missing_token"}
ARMS = ("no_metadata", "no_diagnosis_treatment", *ZERO)


class NativeAblations(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        package = patch("trainers.native._package_identity", return_value="a"*64)
        package.start()
        self.addCleanup(package.stop)
        self.train, self.val = synthetic(Settings(steps=48, mask_probability=.6), count=16)
        self.batch = next(iter(DataLoader(self.val, batch_size=2)))

    def model(self, arm="none"):
        torch.random.default_generator.manual_seed(7)
        return build(self.train, replace(PLAN, ablation=arm)).eval()

    def tokens(self, model):
        captured = []

        def record(module, args, kwargs):
            captured.extend((args[0].detach(), kwargs["attn_mask"].mask))

        hook = model.encoder_model.encoder.register_forward_pre_hook(record, with_kwargs=True)
        try:
            forward(model, self.batch)
        finally:
            hook.remove()
        return captured

    def test_metadata_fallback_and_selectivity(self):
        fields = self.batch["metadata"]
        fields.update(diagnosis_type=["type1", "type2"], insulin_treatment=["injections", "open_loop"],
                      biological_sex=["female", "male"], age=torch.tensor([20., 60.]),
                      bmi=torch.tensor([21., 27.]))
        self.train.stats.support = [f"unknown_{name}" for name in fields] + [
            "type1", "type2", "female", "male", "age", "bmi", "injections", "open_loop"]
        base = self.model()
        x, mask = self.tokens(base)
        unknown = base.encoder_model.embed_metadata(None, 2)
        for arm, indices in (("no_diagnosis_treatment", [0, 2]), ("no_metadata", list(range(5)))):
            model = self.model(arm)
            self.assertEqual(model.encoder_model.clinical_support, base.encoder_model.clinical_support)
            expected = x.clone()
            expected[:, [i-8 for i in indices]] = unknown[:, indices]
            y, other = self.tokens(model)
            self.assertTrue(torch.equal(mask, other))
            self.assertTrue(torch.equal(expected, y))
            self.assertFalse(torch.equal(x, y))
            changed = fields.copy()
            for i in indices:
                name = ("diagnosis_type", "biological_sex", "insulin_treatment", "age", "bmi")[i]
                changed[name] = fields[name][::-1] if i < 3 else fields[name].flip(0)
            with patch.dict(self.batch, metadata=changed):
                self.assertTrue(torch.equal(y, self.tokens(model)[0]))

    def test_zero_vectors_initialization_masks_and_gradients(self):
        self.batch["x"].zero_()  # Isolate one missing patch, including event channels.
        self.batch["x"][:, :24, 0] = -9
        self.batch["x"][:, 24:, 0] = -6
        base = self.model()
        rng = torch.get_rng_state()
        x, mask = self.tokens(base)
        self.assertTrue(mask[..., :-8, 0].all())
        self.assertFalse(mask[..., 1].any())
        for arm in ARMS:
            model = self.model(arm)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for key, tensor in base.state_dict().items():
                expected = torch.zeros_like(tensor) if key == ZERO.get(arm) else tensor
                self.assertTrue(torch.equal(expected, model.state_dict()[key]), key)
            if arm not in ZERO:
                continue
            y, other = self.tokens(model)
            self.assertTrue(torch.equal(mask, other))
            if arm == "no_missing_token":
                self.assertTrue(torch.equal(x[:, 1:], y[:, 1:]))
                torch.testing.assert_close(x[:, :1], y[:, :1] + base.missing_token)
            else:
                delta = base.encoder_model.channel_tokens.repeat_interleave(2, dim=0).squeeze(1)
                torch.testing.assert_close(x[:, :6], y[:, :6] + delta)
                self.assertTrue(torch.equal(x[:, 6:], y[:, 6:]))
            forward(model, self.batch)[1].sum().backward()
            vector = model.get_parameter(ZERO[arm])
            self.assertFalse(vector.requires_grad)
            self.assertIsNone(vector.grad)

    def train_to(self, path, plan, step, resume=False):
        return fit(self.train, self.val, plan, path, digest="b"*64, expected={"Ohio"},
                   until_update=step, resume=resume, device="cpu")[0]

    def frozen(self, path, plan):
        return load_frozen_checkpoint(
            path, self.val, plan=plan, package_sha256="a"*64, split="b"*64,
            inputs=input_digest(self.train, self.val), train_windows=16,
            validation_windows=16, update=3, best_update=2, expected={"Ohio"})

    def test_legacy_resume_and_default_parity(self):
        old, new = self.root / "old", self.root / "new"
        self.train_to(old, PLAN, 3)
        state = read_state(old)
        for cfg in (state["config"], state["best"]):
            for key in ("ablation", "architecture", "optimize_alarms"):
                cfg["plan"].pop(key, None)
        torch.save(state, old / "latest.pt")
        torch.save(state["best"], old / "best.pt")
        self.frozen(old, PLAN)
        self.train_to(old, PLAN, 4, resume=True)
        self.train_to(new, replace(PLAN, ablation="none"), 4)
        a, b = read_state(old), read_state(new)
        for key in ("model", "optimizer", "scheduler", "history", "draws"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)

    def test_identity_frozen_restore_and_resume(self):
        for arm in ARMS:
            path = self.root / arm
            plan = replace(PLAN, ablation=arm)
            self.assertEqual(PLAN.objective, plan.objective)
            self.train_to(path, plan, 2)
            with self.assertRaises(ValueError):
                self.train_to(path, PLAN, 3, resume=True)
            original = self.train_to(path, plan, 3, resume=True)
            with self.assertRaises(ValueError):
                self.frozen(path, PLAN)
            frozen = self.frozen(path, plan)
            torch.testing.assert_close(forward(original, self.batch), forward(frozen, self.batch),
                                       rtol=1e-5, atol=1e-6)
            if arm in ZERO:
                state = read_state(path)
                state["best"]["model"][ZERO[arm]].fill_(1.)
                torch.save(state, path / "latest.pt")
                torch.save(state["best"], path / "best.pt")
                with self.assertRaises(ValueError):
                    self.frozen(path, plan)
                with self.assertRaises(ValueError):
                    restore(path / "best.pt", self.val, "b"*64)
                with self.assertRaises(ValueError):
                    self.train_to(path, plan, 4, resume=True)

    def test_only_full_native_architecture(self):
        for plan in (lstm_plan(PLAN), replace(PLAN, architecture="matched", mode="none"),
                     replace(PLAN, include_metadata=False), replace(PLAN, channel_tokens=False)):
            with self.assertRaises(ValueError):
                replace(plan, ablation="no_missing_token")
        with self.assertRaises(ValueError):
            replace(PLAN, ablation="other")
