"""Generated CPU checkpoints only. No hardware query or external files."""
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from data.windows import Settings, TrainingStats, Windows
from trainers.lr_schedule import CosineAnnealingWarmupRestarts
from trainers.native import fit, lstm_plan, lstm_windows
from trainers.native_pilot import PLAN, synthetic, read_state
from trainers.native_run import random_state, restore_random
from trainers.resume_state import check_resume_state, _schedule

SMALL = replace(PLAN, token_size=16, encoder_layers=1, batch_size=3,
                batches_per_epoch=3, epochs=10, lr_interval=2, patience=None)


def _roundtrip(state):
    # torch.save preserves tensor views and shared storage.
    stream = BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True, map_location="cpu")


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_random, random_state())
        train, self.val = synthetic(Settings(steps=312, mask_probability=.3), count=5)
        first = train.series[0]
        second = deepcopy(first)
        second.record = replace(first.record, person="generated-extra",
                                clinical=replace(first.record.clinical, diagnosis="type2",
                                                 sex="female", age=-1.))
        second.origins = second.origins[:2]
        stats = TrainingStats([first, second])
        self.train = Windows([first, second], stats, augment=True)
        self.val.stats = stats

    def generate(self, plan=SMALL, update=4):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated"
            train, val = self.train, self.val
            if plan.architecture == "lstm":
                train, val = lstm_windows(train), lstm_windows(val)
            kw = dict(plan=plan, update=update, expected={"Ohio"}, device="cpu")
            args = dict(digest="generated", expected={"Ohio"}, checkpoint_every=2)
            fit(train, val, plan, path, until_update=update, **args)
            return read_state(path), train, kw

    def test_architectures_and_sparse_tokens(self):
        plans = [replace(SMALL, ablation=a) for a in (
            "none", "no_diagnosis_treatment", "no_metadata", "no_missing_token",
            "no_channel_embedding", "context_1d")]
        plans += [replace(SMALL, mode="cgm", optimize_alarms=False),
                  replace(SMALL, mode="none", optimize_alarms=False),
                  replace(SMALL, mode="none", architecture="matched"), lstm_plan(SMALL)]
        for plan in plans:
            with self.subTest(arm=plan.ablation, arch=plan.architecture, mode=plan.mode):
                state, train, kw = self.generate(plan)
                before = random_state()
                lr = check_resume_state(state, train, **kw)
                self.assertEqual(lr, state["performance"][-1]["next_lr"])
                after = random_state()
                self.assertTrue(torch.equal(before.pop("torch"), after.pop("torch")))
                self.assertEqual(before, after)
                if plan.architecture == "lstm":
                    self.assertEqual(lr, .001)
                    self.assertIsNone(state["scheduler"])
                elif plan.ablation != "no_metadata":
                    self.assertTrue(any(v["step"] < kw["update"] for v in
                                        state["optimizer"]["state"].values()))

    def test_corrupt_resume(self):
        state, train, kw = self.generate()
        index = next(i for i, v in state["optimizer"]["state"].items() if v["step"] < 4)
        def rejects(change):
            altered = deepcopy(state)
            change(altered)
            with self.assertRaises(ValueError):
                check_resume_state(altered, train, **kw)
        for change in (
            lambda s: s.update(draws=0),
            lambda s: s.update(update=3),
            lambda s: s.update(status="complete"),
            lambda s: s["config"]["plan"].update(mode="cgm"),
            lambda s: s["optimizer"]["param_groups"][0].update(lr=.01),
            lambda s: s["optimizer"]["param_groups"][1].update(weight_decay=.1),
            lambda s: s["optimizer"]["param_groups"][0]["params"].reverse(),
            lambda s: s["optimizer"]["state"].pop(index),
            lambda s: s["optimizer"]["state"][index]["step"].fill_(4),
            lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1),
            lambda s: s["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
            lambda s: s["optimizer"]["state"][0].update(exp_avg=torch.zeros(2)),
            lambda s: s["optimizer"]["state"][0]["step"].sub_(1),
            lambda s: s["scheduler"].update(step_in_cycle=1),
            lambda s: s["scheduler"].update(cycle=1),
            lambda s: s["scheduler"].update(warmup_steps=1),
            lambda s: s["performance"][-1].update(next_lr=0.),
            lambda s: s["history"].clear(),
            lambda s: s["history"][0].update(score=0.),
            lambda s: s["best"].update(draws=1),
            lambda s: s["rng"].update(torch=torch.zeros(14, dtype=torch.uint8)),
            lambda s: s["rng"].update(cuda=torch.zeros(16, dtype=torch.uint8)),
            lambda s: s["rng"].update(python=(3, (), None)),
            lambda s: s["rng"].update(numpy=(None, [], 0, 0, 0.)),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                rejects(change)

    def test_embedded_best(self):
        state, train, kw = self.generate()
        self.assertLess(state["best"]["update"], kw["update"])
        for change in (
            lambda b: b.update(epoch=1),
            lambda b: b.update(epoch=False),
            lambda b: b.update(model={}),
            lambda b: b["model"].pop("missing_token"),
            lambda b: b["model"].update(extra=torch.ones(1)),
            lambda b: b["model"].update(missing_token=0),
            lambda b: b["model"].update(missing_token=b["model"]["missing_token"].double()),
            lambda b: b["model"].update(missing_token=b["model"]["missing_token"].flatten()),
            lambda b: b["model"]["missing_token"].fill_(float("nan")),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                altered = deepcopy(state)
                change(altered["best"])
                with self.assertRaises(ValueError):
                    check_resume_state(_roundtrip(altered), train, **kw)

        state, train, kw = self.generate(update=SMALL.batches_per_epoch)
        self.assertEqual(state["best"]["update"], kw["update"])
        check_resume_state(state, train, **kw)
        state["best"]["model"]["missing_token"].add_(1)
        with self.assertRaises(ValueError):
            check_resume_state(_roundtrip(state), train, **kw)

    def test_adam_storage(self):
        state, train, kw = self.generate()
        for change in (
            lambda v, s: v.update(exp_avg=torch.zeros(1).expand_as(v["exp_avg"])),
            lambda v, s: v.update(exp_avg_sq=torch.zeros(1).expand_as(v["exp_avg_sq"])),
            lambda v, s: v.update(exp_avg=v["exp_avg_sq"].view_as(v["exp_avg"])),
            lambda v, s: v.update(step=s["optimizer"]["state"][1]["step"]),
            lambda v, s: v.update(exp_avg=s["model"]["encoder_model.channel_tokens"]),
            lambda v, s: v.update(exp_avg=s["best"]["model"]["encoder_model.channel_tokens"]),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                altered = deepcopy(state)
                change(altered["optimizer"]["state"][0], altered)
                with self.assertRaises(ValueError):
                    check_resume_state(_roundtrip(altered), train, **kw)

        # Different first-element pointers do not imply independent allocations.
        slot = state["optimizer"]["state"][0]
        packed = torch.stack([slot["exp_avg"], slot["exp_avg_sq"]])
        slot["exp_avg"], slot["exp_avg_sq"] = packed.unbind()
        with self.assertRaisesRegex(ValueError, "Adam storage"):
            check_resume_state(_roundtrip(state), train, **kw)

    def test_packed_model_weights(self):
        state, train, kw = self.generate()
        weights = state["model"]
        # Packed parameters can occupy disjoint slices of a single allocation.
        packed = torch.stack([weights["missing_token"], weights["mask_token"]])
        weights["missing_token"], weights["mask_token"] = packed.unbind()
        check_resume_state(_roundtrip(state), train, **kw)
        weights["mask_token"] = packed[0]
        with self.assertRaises(ValueError):
            check_resume_state(_roundtrip(state), train, **kw)

    def test_early_checkpoint_legacy_and_opaque_cuda(self):
        state, train, kw = self.generate(update=1)
        state["status"] = "checkpoint"
        for key in ("architecture", "ablation", "optimize_alarms"):
            del state["config"]["plan"][key]
        self.assertEqual(check_resume_state(state, train, **kw), 1e-7)
        state["config"]["device"] = kw["device"] = "cuda:0"
        state["rng"]["cuda"] = torch.arange(16, dtype=torch.uint8)
        check_resume_state(state, train, **kw)
        for bad in (None, torch.zeros(16), torch.zeros(15, dtype=torch.uint8),
                    torch.zeros(2, 8, dtype=torch.uint8)):
            state["rng"]["cuda"] = bad
            with self.assertRaises(ValueError):
                check_resume_state(state, train, **kw)

    def test_post_restart_and_no_scheduler(self):
        for plan in (SMALL, replace(SMALL, lr_interval=100)):
            state, train, kw = self.generate(plan, update=7)
            check_resume_state(state, train, **kw)
            self.assertEqual([r["update"] for r in state["history"]], [3, 6])

    def test_actual_continuation_across_cycle_and_sparse_pool_wrap(self):
        plan = replace(SMALL, seed=44, batches_per_epoch=5, epochs=4)
        args = dict(plan=plan, expected={"Ohio"}, device="cpu")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            for start, end in ((0, 3), (3, 4), (4, 6)):
                fit(self.train, self.val, directory=path, digest="generated",
                    until_update=end, resume=bool(start), **args)
                state = read_state(path)
                check_resume_state(state, self.train, update=end, **args)
            self.assertEqual([r["update"] for r in state["history"]], [4, 5])

    def test_production_schedule_against_actual_scheduler(self):
        p = PLAN
        opt = torch.optim.Adam([{"params": [torch.nn.Parameter(torch.zeros(1))]}
                                for _ in range(2)], lr=p.learning_rate)
        actual = CosineAnnealingWarmupRestarts(
            opt, first_cycle_steps=p.cycle_updates // p.lr_interval, cycle_mult=1,
            max_lr=p.learning_rate, min_lr=1e-7, warmup_steps=p.warmup_intervals, gamma=1)
        self.assertEqual(p.cycle_updates, 1662500)
        for tick in range(2 * p.cycle_updates // p.lr_interval + 2):
            for extra in (0, p.lr_interval-1):
                lr, fields = _schedule(p, tick * p.lr_interval + extra)
                self.assertEqual(opt.param_groups[0]["lr"], lr)
                for key, value in fields.items():
                    self.assertEqual(actual.state_dict()[key], value)
            actual.step()
