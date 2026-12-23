"""Small generated CPU segments. Verification reads copies, never a live run."""
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from data.windows import Settings
from trainers.frozen_checkpoint import load_frozen_checkpoint
from trainers.native import Plan, fit, forward, lstm_plan, lstm_windows
from trainers.native_pilot import synthetic
from trainers.native_run import input_digest


PLAN = Plan(epochs=8, batch_size=4, learning_rate=.001, token_size=16, encoder_layers=1,
            weight_decay=.0001, batches_per_epoch=2, lr_interval=2)


def segment(root, plan):
    train, val = synthetic(Settings(steps=96), count=12)
    if plan.architecture == "lstm":
        train, val = map(lstm_windows, (train, val))
    run = root / "run"
    with patch("trainers.native._package_identity", return_value="a"*64):
        model, history = fit(train, val, plan, run, digest="b"*64, expected={"Ohio"},
                             device="cpu", until_update=5)
    args = dict(plan=plan, package_sha256="a"*64, split="b"*64, inputs=input_digest(train, val),
                train_windows=len(train), validation_windows=len(val), update=5,
                best_update=min(history, key=lambda r: r["score"])["update"], expected={"Ohio"})
    return copytree(run, root / "copy"), val, args, model


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class FrozenCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_legacy_native_and_point_models(self):
        plans = [PLAN, replace(PLAN, mode="cgm"), replace(PLAN, architecture="matched", mode="none"),
                 lstm_plan(PLAN)]
        for i, plan in enumerate(plans):
            with self.subTest(arm=plan.architecture, mode=plan.mode):
                path, val, args, reference = segment(self.root / str(i), plan)
                if plan.architecture == "native":
                    latest, best = read(path / "latest.pt"), read(path / "best.pt")
                    for config in (latest["config"], latest["best"], best):
                        config["plan"].pop("architecture", None)
                    torch.save(latest, path / "latest.pt")
                    torch.save(best, path / "best.pt")
                before = torch.get_rng_state()
                model = load_frozen_checkpoint(path, val, **args)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad and p.device.type == "cpu"
                                    for p in model.parameters()))
                torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
                batch = next(iter(DataLoader(val, batch_size=4)))
                with torch.no_grad():
                    torch.testing.assert_close(forward(model, batch), forward(reference, batch),
                                               rtol=1e-5, atol=1e-6)

    def test_independent_expectations_and_scope(self):
        path, val, args, _ = segment(self.root, PLAN)
        for key, wrong in dict(package_sha256="c"*64, split="d"*64, inputs="e"*64,
                               train_windows=99, validation_windows=99, update=6, best_update=3,
                               plan=replace(PLAN, mode="cgm"), purpose="test", expected={"AI4Food"}).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_frozen_checkpoint(path, val, **{**args, key: wrong})
        for obj, field, wrong in [(val, "partition", "test"), (val, "augment", True),
                                  (val.series[0], "partition", "holdout"),
                                  (val, "cfg", replace(val.cfg, stride=2)),
                                  (val.stats, "mean", val.stats.mean + 1)]:
            with patch.object(obj, field, wrong), self.assertRaises(ValueError):
                load_frozen_checkpoint(path, val, **args)

    def test_reject_bad_segment_and_selection(self):
        path, val, args, _ = segment(self.root, PLAN)
        latest = path / "latest.pt"
        pristine = self.root / "run/latest.pt"
        for corrupt in (lambda s: s.update(status="checkpoint"),
                        lambda s: s.update(draws=0),
                        lambda s: s["config"].update(objective="point-only-v1"),
                        lambda s: s["history"].pop(),
                        lambda s: s["history"][0].update(score=0.),
                        lambda s: s["selection"].update(best_update=0),
                        lambda s: s["performance"][0].update(loss=float("inf")),
                        lambda s: next(iter(s["model"].values())).fill_(float("nan"))):
            state = read(pristine)
            corrupt(state)
            torch.save(state, latest)
            with self.assertRaises(ValueError):
                load_frozen_checkpoint(path, val, **args)

    def test_reject_model_changes_and_missing_architecture(self):
        path, val, args, _ = segment(self.root, replace(PLAN, architecture="matched", mode="none"))
        for change in ("different", "missing", "dtype", "nan", "legacy"):
            latest = read(self.root / "run/latest.pt")
            best = read(self.root / "run/best.pt")
            key = next(iter(best["model"]))
            if change == "different":
                best["model"][key].add_(1)
            else:
                for entry in (latest["best"], best):
                    if change == "missing":
                        del entry["model"][key]
                    elif change == "dtype":
                        entry["model"][key] = entry["model"][key].double()
                    elif change == "nan":
                        entry["model"][key].fill_(float("nan"))
                    else:
                        entry["plan"].pop("architecture", None)
                if change == "legacy":
                    latest["config"]["plan"].pop("architecture", None)
            torch.save(latest, path / "latest.pt")
            torch.save(best, path / "best.pt")
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_frozen_checkpoint(path, val, **args)
