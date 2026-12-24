"""Paired source edits for the native forecast-only recorded-event control."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from train_control import control_plan
from trainers.ablation_report import _change
from trainers.frozen_outer_points import predict_frozen_points
from trainers.native import _without_recorded_events, build, fit, forward, losses, restore
from trainers.native_pilot import read_state
from trainers.native_run import input_digest, random_state, restore_random
from trainers.outer_predict import _check_model
from test_frozen_outer_points import fixture


ARM = "no_recorded_events"
BASE = control_plan("none", "off", 42)
PLAN = replace(BASE, ablation=ARM)
SMALL = replace(PLAN, epochs=10, batches_per_epoch=2, lr_interval=2,
                token_size=16, encoder_layers=1, batch_size=4)
O = pd.Timestamp("2021-01-05")
STATS = TrainingStats.from_state(dict(mean=[105., 1., 10.], scale=[10., 1., 5.],
                                      count=[100]*3, tokens=["type1"]))


def data(cadence, events, *, role="train", start=210, earlier=False, jitter=0, prob=.5):
    name = "T1DEXI" if cadence == 5 else "AI4Food"
    record = Recording(name, role, "one", Path(), Clinical(name, "type1"))
    times = pd.date_range(O-pd.Timedelta(minutes=start), O+pd.Timedelta(hours=4),
                          freq=f"{cadence}min")
    f = pd.DataFrame(dict(timestamp=times, available_at=times, cbg=105.+np.arange(len(times))%32))
    f.loc[0, ["timestamp", "available_at"]] += pd.Timedelta(seconds=jitter)
    if earlier:
        before = O-pd.Timedelta(days=3)
        f.loc[len(f)] = [before, before, 157.]
    if events:
        # An available early event changes the unrestricted start. A delayed
        # meal is unavailable until after the chosen origin. Include a gap.
        rows = []
        for minutes, delay, amount in ((900, 720, 1.), (40, 0, 3.), (30, 0, 1.),
                                       (20, 30, 4.), (10, 0, 0.)):
            t = O-pd.Timedelta(minutes=minutes)
            rows.append(dict(timestamp=t, available_at=t+pd.Timedelta(minutes=delay),
                             bolus=amount, carbInput=10*amount, bolus_gap=not amount))
        f["bolus_gap"] = False
        f = pd.concat([f, pd.DataFrame(rows)], ignore_index=True)
    s = Series(record, role, f, Settings(steps=96, mask_probability=prob))
    return Windows([s], STATS, augment=role == "train")


def sample(d, draws=(0,)):
    i = int(d.series[0].origins.searchsorted(O.value))
    assert d.series[0].origins[i] == O.value
    return default_collate([d[i, draw] for draw in draws])


def inputs(batch):
    return _without_recorded_events(batch, 24)


class NoRecordedEvents(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_random, random_state())
        torch.random.default_generator.manual_seed(42)

    def test_plan_and_contrast(self):
        self.assertEqual(control_plan("none", "off", 42, ARM), PLAN)
        self.assertEqual(_change(BASE, PLAN), ARM)
        with self.assertRaises(ValueError):
            _change(PLAN, BASE)
        for changes in (dict(architecture="timexer"), dict(architecture="matched"),
                        dict(architecture="lstm"), dict(mode="cgm"), dict(mode="full"),
                        dict(optimize_alarms=True), dict(seed=43), dict(seed=42.),
                        dict(include_metadata=False), dict(channel_tokens=False)):
            with self.subTest(**changes), self.assertRaises(ValueError):
                replace(PLAN, **changes)

    def test_sensor_start_natural_gap_jitter_and_masks(self):
        for cadence in (5, 15):
            for start, earlier, jitter, leading in ((210, False, 0, 2), (240, False, 120, 1),
                                                    (210, True, 0, 0), (600, False, 0, 0)):
                kw = dict(start=start, earlier=earlier, jitter=jitter, prob=1.)
                a, b = (sample(data(cadence, flag, **kw)) for flag in (False, True))
                self.assertEqual(int(b["pre_cgm_patches"]), leading)
                # The oracle is an ordinary augmented window with no event
                # columns, including no gap column. Never transform the oracle.
                self.assertTrue(torch.equal(inputs(a), a["x"]))
                self.assertTrue(torch.equal(inputs(b), a["x"]))
                self.assertTrue((inputs(b)[:, :24*leading] == -9).all())
                self.assertTrue((inputs(b)[:, 24*leading:] == -6).all())
                self.assertFalse(b["masked"][0, -3, 1])  # Outage suppresses supervision only.
                self.assertFalse(a["masked"][..., 1:].any())
                if leading:
                    self.assertFalse(torch.equal(a["x"][:, :, 0], b["x"][:, :, 0]))
                if jitter:
                    self.assertTrue(b["observed"][0, 47, 0])
            observed = sample(data(cadence, True, start=240, jitter=120, prob=1e-12))
            self.assertEqual(inputs(observed)[0, 47, 0].item(), 0.)
            with self.assertRaises(ValueError):
                inputs({"x": b["x"]})

    def test_independent_event_masks_and_reserved_values(self):
        for cadence in (5, 15):
            a, b = (sample(data(cadence, flag), range(32)) for flag in (False, True))
            self.assertTrue(torch.equal(inputs(b), a["x"]))
            masks = a["x"] == -6
            self.assertTrue((masks[:, -3, 1] & ~masks[:, -3, 2]).any())
            self.assertTrue((~masks[:, -3, 1] & masks[:, -3, 2]).any())
            event_only = ~masks[..., 0].any(1) & masks[..., 1:].any((1, 2))
            self.assertTrue(event_only.any())
            with self.assertRaises(ValueError):
                inputs({"x": a["x"][event_only]})
            # A recorded amount at the training mean is a real event.
            d = data(cadence, True, role="validation")
            row = sample(d)
            self.assertTrue((row["x"][0, -7, 1:] == 0.).all())
            self.assertTrue((inputs(row)[0, -7, 1:] == -9.).all())
            for sentinel in (-6., -9.):
                d.stats = TrainingStats.from_state(dict(STATS.state(), mean=[105., 1.-sentinel, 10.]))
                with self.assertRaisesRegex(ValueError, "reserved sentinel"):
                    sample(d)

    def test_gradient_dropout_and_unaugmented_sensitivity(self):
        for cadence in (5, 15):
            a, b = (data(cadence, flag) for flag in (False, True))
            np.testing.assert_array_equal(a.series[0].origins, b.series[0].origins)
            self.assertNotEqual(input_digest(a), input_digest(b))
            left, right = (sample(d, range(16)) for d in (a, b))
            self.assertTrue(torch.equal(inputs(left), left["x"]))
            self.assertTrue(torch.equal(inputs(right), left["x"]))
            before = right["x"].clone()
            torch.random.default_generator.manual_seed(8)
            model = build(b, SMALL)
            torch.random.default_generator.manual_seed(8)
            reference = build(a, replace(SMALL, ablation="none"))
            torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
            rng = torch.get_rng_state()

            def run(m, batch):
                torch.set_rng_state(rng)
                with torch.no_grad():
                    forecast = forward(m, batch)[1]
                torch.set_rng_state(rng)
                m.zero_grad(set_to_none=True)
                parts = losses(m, batch, STATS, SMALL if m is model else replace(SMALL, ablation="none"))
                sum(parts.values()).backward()
                grads = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
                return forecast, parts, grads, torch.get_rng_state()

            deleted = run(reference, left)
            self.assertTrue(any(g.count_nonzero() for g in deleted[2].values()))
            for batch in (left, right):
                torch.testing.assert_close(run(model, batch), deleted, rtol=0, atol=0)
            unrestricted = run(reference, right)
            self.assertFalse(torch.equal(deleted[0], unrestricted[0]))
            self.assertFalse(torch.equal(deleted[-1], rng))
            self.assertTrue(torch.equal(deleted[-1], unrestricted[-1]))
            self.assertTrue(torch.equal(right["x"], before))
            a, b = (sample(data(cadence, flag, role="validation")) for flag in (False, True))
            self.assertTrue(torch.equal(inputs(b)[:, :, 0], b["x"][:, :, 0]))
            self.assertEqual(inputs(b)[0, -43, 0], 0.)
            self.assertEqual(bool(b["interpolated"].any()), cadence == 15)
            model.eval()
            reference.eval()
            y = forward(model, b)[1]
            self.assertTrue(torch.equal(y, forward(model, a)[1]))
            self.assertFalse(torch.equal(forward(reference, b)[1], forward(reference, a)[1]))
            b["x"][0, -1, 0] += 1.
            self.assertFalse(torch.equal(y, forward(model, b)[1]))

    def test_fit_and_resume_identity(self):
        for cadence in (5, 15):
            with self.subTest(cadence=cadence):
                self.compare_runs(cadence)

    def compare_runs(self, cadence):
        with TemporaryDirectory() as root:
            def run(events, name, end, resume=False, plan=SMALL):
                train, val = (data(cadence, events, role=role) for role in ("train", "validation"))
                path = Path(root) / name
                fit(train, val, plan, path, digest="fixed", expected={train.series[0].cohort},
                    until_update=end, resume=resume, device="cpu",
                    prefetch_training=resume, prefetch_validation=resume)
                state = read_state(path)
                self.assertEqual(state["config"]["inputs"], input_digest(train, val))
                return state

            a = run(False, "plain", 3)
            b = run(True, "events", 3)
            run(True, "split", 1)
            with self.assertRaises(ValueError):
                run(False, "split", 3, True)
            with self.assertRaises(ValueError):
                run(True, "split", 3, True, replace(SMALL, ablation="none"))
            resumed = run(True, "split", 3, True)
            deleted = run(False, "deleted", 3, plan=replace(SMALL, ablation="none"))
            reference = run(True, "ref", 3, plan=replace(SMALL, ablation="none"))
            self.assertEqual(reference["optimizer"]["param_groups"], b["optimizer"]["param_groups"])
            self.assertEqual(reference["config"]["inputs"], b["config"]["inputs"])
            for state in (a, deleted, resumed, reference):
                self.assertTrue(torch.equal(state["rng"]["torch"], b["rng"]["torch"]))
                for key in ("numpy", "python", "cuda"):
                    self.assertEqual(state["rng"][key], b["rng"][key])
            for state in (a, deleted, resumed):
                for key in ("model", "optimizer", "scheduler", "history", "selection", "draws"):
                    torch.testing.assert_close(state[key], b[key], rtol=0, atol=0)
                torch.testing.assert_close(state["best"]["model"], b["best"]["model"], rtol=0, atol=0)
            val = data(cadence, True, role="validation")
            restored = restore(Path(root)/"split"/"best.pt", val, "fixed")
            self.assertTrue(restored.no_recorded_events)
            self.assertIsNone(resumed["history"][0]["alarm_bce"])

    def test_frozen_plan_identity(self):
        with TemporaryDirectory() as root:
            plan = replace(PLAN, token_size=16, encoder_layers=1)
            path, verified, rows, kw = fixture(Path(root), plan)
            point = predict_frozen_points(path, verified, rows, **kw)
            point.reverify(point.prediction_sha256)
            self.assertEqual(point.binding.plan, plan)
            ref = replace(plan, ablation="none")
            with self.assertRaises(ValueError):
                predict_frozen_points(path, verified, rows, **dict(kw, plan=ref))
            for a, b in ((ref, plan), (plan, ref)):
                wrong = build(rows.data, a).eval().requires_grad_(False)
                with self.assertRaises(ValueError):
                    _check_model(wrong, rows.data, b, "cpu")
