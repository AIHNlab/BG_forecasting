import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

import torch
from torch.utils.data import DataLoader

from trainers.native import Plan, fit, build, evaluate, forward, losses, restore
from trainers.native_linear import Linear
from trainers.native_metrics import Metrics, alarm_losses
from pathlib import Path
import pandas as pd
import numpy as np
from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, Windows, TrainingStats, UniformWindowSampler

def example(role='train', name='Ohio2018', person='a', n=90, cfg=None):
    ts=pd.date_range('2020', periods=n, freq='5min' if name!='AI4Food' else '15min')
    frame=pd.DataFrame(dict(timestamp=ts,cbg=np.arange(n)+90.,
                      bolus=np.where(np.arange(n)%11==0,2.,np.nan),
                      carbInput=np.where(np.arange(n)%15==0,30.,np.nan)))
    record=Recording(name, person, role, Path('source'), Clinical('synthetic'))
    return Series(record, role, frame, cfg or Settings(steps=48, mask_probability=.6)), frame

PLAN = Plan(epochs=2, batch_size=16, learning_rate=.0001, token_size=16,
            encoder_layers=1, weight_decay=.01, patience=1, lr_interval=2, batches_per_epoch=3)


class NativeWindowsTests(unittest.TestCase):
    def test_delayed_availability_and_future_invariance(self):
        cfg = Settings(steps=48, mask_probability=1.)
        s, f = example(cfg=cfg)
        stats = TrainingStats([s])
        t = f.timestamp.iloc[23]
        f["available_at"] = f.timestamp
        f.loc[24:, ["cbg", "bolus", "carbInput"]] = 500.
        f.loc[len(f)] = dict(timestamp=f.timestamp.min()-pd.Timedelta(minutes=15),
                              available_at=t+pd.Timedelta(minutes=1), bolus=3.)
        s2 = Series(s.record, "train", f, cfg)
        for augment in (False, True):
            a, b = [Windows([r], stats, augment=augment)[0] for r in (s, s2)]
            for key in ("x", "observed", "masked", "target", "padding", "interpolated"):
                np.testing.assert_equal(a[key], b[key])
            self.assertNotEqual(a["future"][0], b["future"][0])
        with self.assertRaises(ValueError):
            s.inputs(s.origins[0]-1, np.zeros((48, 3), bool))

    def test_interpolation_support_and_labels(self):
        s, f = example(name="AI4Food")
        ds = Windows([s], TrainingStats([s]))
        a = ds[0]
        self.assertEqual(a["origin"], s.times[7])
        self.assertTrue((a["x"][-24:-22, 0] == -9).all())
        self.assertEqual(a["interpolated"].sum(), 14)
        self.assertEqual(np.isfinite(a["future"]).sum(), 8)
        self.assertTrue(np.isfinite(a["future"][[5,11,23]]).all())
        mask = np.zeros((48, 3), bool)
        mask[-4, 0] = True
        x = s.inputs(s.times[7], mask)[0]
        self.assertTrue(np.isnan(x[-6:-1, 0]).all())
        gap = Series(s.record, "train", f.drop(index=5), s.cfg)
        self.assertEqual(gap.origins[0], s.times[13])
        self.assertTrue(np.isnan(gap.inputs(s.times[13], mask)[0][-25, 0]))

    def test_two_minute_match_is_inclusive_for_history_and_targets(self):
        s, frame = example()
        self.assertEqual((s.cfg.jitter_seconds, s.cfg.target_seconds), (120., 120.))
        origin = s.times[23]
        for seconds in (-121, -120, 120, 121):
            with self.subTest(seconds=seconds):
                changed = frame.copy()
                changed.loc[[22, 29, 35, 47], "timestamp"] += pd.Timedelta(seconds=seconds)
                series = Series(s.record, "train", changed, s.cfg)
                matches = abs(seconds) <= 120
                self.assertEqual(origin in series.origins, matches)
                y, offsets = series.targets(origin)
                for i in (5, 11, 23):
                    if matches:
                        self.assertEqual(y[i], frame.cbg.iloc[24 + i])
                        self.assertEqual(offsets[i], seconds)
                    else:
                        self.assertTrue(np.isnan(y[i]) and np.isnan(offsets[i]))
                self.assertEqual(y[0], frame.cbg.iloc[24])

    def test_outage_must_be_known_at_onset(self):
        s, frame = example(name="AI4Food")
        t = frame.timestamp.iloc[7]
        frame["available_at"] = frame.timestamp
        frame["bolus_gap"] = False
        frame.loc[7, "bolus"] = 3.
        frame.loc[len(frame)] = dict(timestamp=t-pd.Timedelta(seconds=1),
                                     available_at=t+pd.Timedelta(seconds=1), bolus_gap=True)
        with self.assertRaisesRegex(ValueError, "Delayed outage"):
            Series(s.record, "train", frame, s.cfg)

    def test_measured_only_and_outage(self):
        # An explicit legacy setting retains its midpoint tie rule.
        s, f = example(cfg=Settings(steps=48, target_seconds=150.))
        f.loc[29, "timestamp"] += pd.Timedelta(seconds=150)
        f.loc[30, "cbg"] = np.nan
        f.loc[21, "bolus_gap"] = True
        f["bolus_gap"] = f.bolus_gap.eq(True)
        s = Series(s.record, "train", f, s.cfg)
        y, off = s.targets(s.times[23])
        self.assertEqual(off[5], 150)
        self.assertTrue(np.isnan(y[6]))
        h = np.ones((48,3), bool)
        self.assertFalse(s.inputs(s.times[23], h)[3][-3, 1])
        f.loc[4, "cbg"] = np.nan
        gap = Series(s.record, "train", f, s.cfg)
        self.assertNotIn(s.times[23], gap.origins)

    def test_scaling_and_matched_channel_withholding(self):
        s, _ = example()
        v, _ = example("validation")
        stats = TrainingStats([s])
        self.assertEqual(stats.mean[1], 2.)
        with self.assertRaises(ValueError):
            TrainingStats([s, v])
        with self.assertRaises(ValueError):
            Windows([v], stats, augment=True)
        a = Windows([v], stats)[5]
        b = Windows([v], stats, withhold=["bolus", "carbInput"])[5]
        self.assertTrue((b["x"][:, 1:] == -9).all())
        np.testing.assert_equal(a["future"], b["future"])
        np.testing.assert_equal(a["x"][:, 0], b["x"][:, 0])
        self.assertEqual(a["origin"], b["origin"])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        train, _ = example()
        val, _ = example("validation", person="b")
        stats = TrainingStats([train])
        self.train = Windows([train], stats, augment=True)
        self.val = Windows([val], stats)

    def test_uniform_stream_carries_across_epochs_and_replays(self):
        # Unequal recording lengths must contribute exactly their window counts.
        other, _ = example(name="AI4Food", person="c", n=15)
        train = Windows([*self.train.series, other], self.train.stats, augment=True)
        size = len(train)
        draws = 2 * size // 3 + 1
        sampler = UniformWindowSampler(train, draws=draws, seed=42)
        stream = []
        for epoch in range(4):
            sampler.set_epoch(epoch)
            chunk = list(sampler)
            self.assertEqual(len(chunk), draws)
            stream.extend(chunk)
        for p in range(2):
            self.assertCountEqual(stream[p * size:(p + 1) * size],
                                  [(i, p) for i in range(size)])
        self.assertNotEqual([i for i, _ in stream[:size]],
                            [i for i, _ in stream[size:2 * size]])
        replay = UniformWindowSampler(train, draws=draws, seed=42)
        replay.set_epoch(2)
        self.assertEqual(list(replay), stream[2 * draws:3 * draws])
        other_order = UniformWindowSampler(train, draws=draws, seed=43)
        self.assertNotEqual(list(other_order), stream[:draws])

    def test_matched_arm_batches_and_masks(self):
        # Even a small pool can cross a pass boundary mid-batch.
        batches = []
        for mode in ("full", "cgm", "none"):
            plan = replace(PLAN, mode=mode, batches_per_epoch=9)
            sampler = UniformWindowSampler(self.train, draws=plan.batch_size * plan.batches_per_epoch,
                                           seed=plan.seed)
            sampler.set_epoch(1)
            loader = DataLoader(self.train, batch_size=plan.batch_size, sampler=sampler)
            self.assertEqual(len(loader), 9)
            batches.append([(b["origin"], b["masked"]) for b in loader])
        for arm in batches[1:]:
            torch.testing.assert_close(arm, batches[0])
        self.assertTrue(any(np.any(self.train[i, 0]["masked"] != self.train[i, 1]["masked"])
                            for i in range(len(self.train))))

    def test_sampler_scope_and_defaults(self):
        plan = Plan(100, 32, 1e-5, 256, 6, 1e-4, 100)
        self.assertEqual(plan.batches_per_epoch * plan.batch_size, 2_660_128)
        with self.assertRaises(ValueError):
            replace(plan, batches_per_epoch=0)
        s, _ = example(cfg=replace(self.train.cfg, stride=10))
        thin = Windows([s], self.train.stats, augment=True)
        for invalid in (self.val, thin):
            with self.assertRaises(ValueError):
                UniformWindowSampler(invalid, draws=16, seed=42)

    def test_scoring_order_and_alarm_separation(self):
        metrics = Metrics()
        batch = dict(cohort=["A", "A", "A", "B"], person=["1","1","2","1"],
                     future=torch.zeros(4,24))
        pred = torch.tensor([3.,4.,7.,20.])[:,None].expand(-1,24)
        metrics.add(batch, pred, (torch.ones(4), torch.ones(4)))
        report = metrics.report(["A", "B"])
        self.assertAlmostEqual(report["score"], ((np.sqrt(12.5)+7)/2+20)/2)
        self.assertEqual(report["cohorts"]["A"]["people"], [2,2,2])
        with self.assertRaises(ValueError):
            metrics.report(["A","B","C"])
        batch["future"].fill_(float("nan"))
        self.assertEqual(alarm_losses(torch.ones(4),batch["future"],high=False).numel(), 0)

    def test_separation_and_frozen_scaling(self):
        from pipeline.native_data import datasets, DEVELOPMENT
        self.assertEqual(len(DEVELOPMENT), 9)
        bad, _ = example("validation")
        with self.assertRaises(ValueError):
            fit(self.train, Windows([bad], self.train.stats), PLAN, None,
                digest="synthetic", expected=["Ohio"])
        holdout, _ = example("holdout", "Shanghai_T1DM")
        with self.assertRaises(ValueError):
            datasets({"holdout": [holdout]})
        state = self.train.stats.state()
        frozen = datasets({"holdout": [holdout]}, frozen=state)
        self.assertEqual(frozen["holdout"].stats.state(), state)
        mislabeled, _ = example("train", "Glucobench_Broll")
        with self.assertRaises(ValueError):
            TrainingStats([mislabeled])

    def test_training_path_and_masks(self):
        batch = next(iter(DataLoader(self.train, 16)))
        for mode in ("full", "cgm", "none"):
            plan = replace(PLAN, mode=mode)
            model = build(self.train, plan)
            parts = losses(model, batch, self.train.stats, plan)
            self.assertTrue(torch.isfinite(sum(parts.values())))
            parts["reconstruction"].backward()
            gradients = [p.grad.abs().sum() for p in model.encoder_model.parameters() if p.grad is not None]
            self.assertEqual(bool(sum(gradients) > 0), mode != "none")
            if mode == "none":
                self.assertEqual(parts["reconstruction"].item(), 0.)
        model.eval()
        batch["x"][:, -24:] = -6
        rec = forward(model,batch)[0]
        for j in (1, 2):
            self.assertFalse(torch.allclose(rec[:, -24:, 0], rec[:, -24:, j]))
        batch["future"].fill_(float("nan"))
        self.assertEqual(sum(losses(model, batch, self.train.stats, plan).values()).item(),0)

    def test_fit_restore_best_and_guard(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fit"
            model, history = fit(self.train, self.val, PLAN, path,
                                 digest="synthetic", expected=["Ohio"])
            report = evaluate(model, self.val, PLAN.batch_size, expected=["Ohio"])
            self.assertAlmostEqual(report["score"], min(h["score"] for h in history))
            state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state["train_windows"], len(self.train))
            self.assertEqual(state["draws"], state["update"] * PLAN.batch_size)
            self.assertEqual(state["plan"]["batches_per_epoch"], 3)
            self.assertEqual(report["cohorts"]["Ohio"]["windows"],
                             [len(self.val) - h for h in (6, 12, 24)])
            with self.assertRaises(ValueError):
                restore(path/"best.pt", self.val, "another")
            legacy, _ = example("validation", person="b", cfg=replace(self.val.cfg, target_seconds=150.))
            with self.assertRaises(ValueError):
                restore(path/"best.pt", Windows([legacy], self.val.stats), "synthetic")
            with self.assertRaises(ValueError):
                fit(self.train, self.train, PLAN, path, digest="synthetic", expected=["Ohio"])

    def test_schedule_is_independent_of_pause(self):
        plan = replace(PLAN, epochs=100, batches_per_epoch=83_129, lr_interval=2500)
        self.assertEqual(plan.schedule_intervals, 3325)
        self.assertEqual(plan.cycle_updates, 1_662_500)
        self.assertEqual(plan.warmup_intervals, 99)
        self.assertEqual(plan.max_updates, 8_312_500)
        self.assertEqual(plan.batches_per_epoch * 20 - plan.cycle_updates, 80)
        for kwargs in (dict(patience=0), dict(min_delta=-.01), dict(min_delta=float("nan"))):
            with self.assertRaises(ValueError):
                replace(plan, **kwargs)

    def test_resume_across_restart(self):
        plan = replace(PLAN, epochs=7, batches_per_epoch=5, batch_size=4, lr_interval=1,
                       patience=None)
        args = dict(digest="synthetic", expected=["Ohio"], checkpoint_every=2)
        def checkpoint(path):
            return torch.load(path / "latest.pt", map_location="cpu", weights_only=True)

        def same(a, b):
            if torch.is_tensor(a):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            elif isinstance(a, dict):
                self.assertEqual(set(a), set(b))
                for key in a:
                    same(a[key], b[key])
            elif isinstance(a, (list, tuple)):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    same(x, y)
            else:
                self.assertEqual(a, b)

        with tempfile.TemporaryDirectory() as root:
            direct, split = Path(root) / "direct", Path(root) / "split"
            fit(self.train, self.val, plan, direct, until_update=24, **args)
            early, history = fit(self.train, self.val, plan, split, until_update=2, **args)
            self.assertIsNone(early)
            self.assertEqual(history, [])
            for changed in (replace(plan, mode="cgm"), replace(plan, epochs=8)):
                with self.assertRaises(ValueError):
                    fit(self.train, self.val, changed, split, resume=True, **args)
            with patch.object(self.val.series[0], "values", self.val.series[0].values + 1):
                with self.assertRaises(ValueError):
                    fit(self.train, self.val, plan, split, resume=True, **args)
            fit(self.train, self.val, plan, split, until_update=7, resume=True, **args)
            paused = checkpoint(split)
            self.assertEqual(paused["scheduler"]["cycle"], 1)
            self.assertEqual(paused["scheduler"]["step_in_cycle"], 0)
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(paused["draws"], 28)
            self.assertEqual([r["update"] for r in paused["history"]], [5, 7])
            fit(self.train, self.val, plan, split, until_update=24, resume=True, **args)
            a, b = checkpoint(direct), checkpoint(split)
            for key in ("model", "optimizer", "scheduler", "rng", "selection", "history", "best"):
                same(a[key], b[key])
            for state in (a, b):
                self.assertEqual(state["draws"], 96)
                self.assertTrue(all(row["windows_per_second"] > 0 for row in state["performance"]))
            def lr(state):
                return [(row["update"], row["next_lr"]) for row in state["performance"]]
            self.assertEqual(lr(a), lr(b))
            sampler = UniformWindowSampler(self.train, draws=20, seed=plan.seed)
            sampler.set_epoch(1)
            order = list(sampler)
            sampler.set_epoch(1, skip=8)
            self.assertEqual(list(sampler), order[8:])

    def test_cycle_patience_keeps_small_improvements(self):
        plan = replace(PLAN, epochs=7, batches_per_epoch=5, batch_size=2, lr_interval=1)
        args = dict(digest="synthetic", expected=["Ohio"])
        scores = [dict(score=x) for x in (26., 25.9, 26.2, 25.88)]
        with tempfile.TemporaryDirectory() as root, patch("trainers.native.evaluate",
                                                        side_effect=scores):
            path = Path(root) / "run"
            _, history = fit(self.train, self.val, plan, path, **args)
            self.assertEqual([h["update"] for h in history], [5, 7, 10, 14])
            latest = torch.load(path / "latest.pt", weights_only=True)
            self.assertEqual(latest["status"], "early_stop")
            self.assertEqual(latest["selection"]["completed"], 2)
            self.assertEqual(latest["selection"]["reference"], 25.9)
            self.assertEqual(latest["selection"]["best"], 25.88)
            self.assertEqual(torch.load(path / "best.pt", weights_only=True)["update"], 14)
            with self.assertRaises(ValueError):
                fit(self.train, self.val, plan, path, resume=True, **args)

    def test_global_and_local_linear(self):
        lm = Linear(self.train, batch_size=16)
        report = lm.evaluate(self.val)
        for name in ("local", "global"):
            self.assertLess(report[name]["score"], .001)
        self.assertGreater(report["persistence"]["score"], 0)
        other, _ = example("holdout", "Glucobench_Broll")
        data = Windows([other], self.train.stats)
        result = lm.evaluate(data)
        self.assertNotIn("local", result)
        self.assertLess(result["global"]["score"], .001)
        with self.assertRaises(ValueError):
            Linear(data)
