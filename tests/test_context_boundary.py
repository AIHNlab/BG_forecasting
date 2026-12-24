"""Prefix edits at source level, holding origin, scaler and mask draw fixed."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.limited_context import DAY, reconstruction_suffix, visible_history
from trainers.native import build, forward, losses
from trainers.native_pilot import PLAN
from trainers.reconstruction import _event_support, reconstruction_loss


ORIGIN = pd.Timestamp("2021-11-08", tz="America/New_York")
CUT = ORIGIN - pd.Timedelta(hours=24)
NS = pd.Timedelta(nanoseconds=1)
STATS = TrainingStats.from_state(dict(mean=[100., 1., 10.], scale=[10., 1., 5.],
                                      count=[100]*3, tokens=[]))
CONTROL = replace(PLAN, token_size=16, encoder_layers=1, ablation="context_1d")


def frame(cadence, minutes=210):
    t = pd.date_range(ORIGIN - pd.Timedelta(minutes=minutes), ORIGIN + pd.Timedelta(hours=3),
                      freq=f"{cadence}min")
    return pd.DataFrame(dict(timestamp=t, available_at=t, cbg=105. + np.arange(len(t)) % 30,
                             bolus=np.nan, carbInput=np.nan, bolus_gap=False))


def add(source, stamp, available=None, **values):
    row = dict(timestamp=stamp, available_at=stamp if available is None else available,
               bolus_gap=False)
    row.update(values)
    return pd.concat([source, pd.DataFrame([row])], ignore_index=True)


def windows(cadence, source, augment=True):
    name = "T1DEXI" if cadence == 5 else "Shanghai_T2DM"
    record = Recording(name, "synthetic", "visit", Path(), Clinical(name))
    s = Series(record, "train" if augment else "validation", source, Settings())
    return Windows([s], STATS, augment=augment)


def sample(data, draw=0):
    i = int(data.series[0].origins.searchsorted(ORIGIN.value))
    row = data[i, draw]
    if row["origin"] != ORIGIN.value:
        raise AssertionError("Unexpected origin")
    return default_collate([row])


def view(batch):
    return visible_history(batch, DAY)


def args(batch):
    return reconstruction_suffix(batch, torch.ones_like(batch["x"]), DAY)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(23)

    def assert_same(self, a, b):
        self.assertTrue(torch.equal(view(a), view(b)))
        for left, right in zip(args(a), args(b)):
            self.assertTrue(torch.equal(left, right))
        for key in ("future", "origin", "offsets"):
            torch.testing.assert_close(a[key], b[key], equal_nan=True, rtol=0, atol=0)

    def test_short_record_prefix_edits_and_exact_gradients(self):
        for cadence in (5, 15):
            source = frame(cadence)
            source.loc[0, "bolus"] = 3.
            original = windows(cadence, source)
            old = [add(source, CUT - NS, ORIGIN, bolus=8., carbInput=25.),
                   add(source, CUT - pd.Timedelta(minutes=20), cbg=160.)]
            variants = [windows(cadence, s) for s in old]
            for other in variants:
                np.testing.assert_array_equal(original.series[0].origins, other.series[0].origins)
            # Select one paired draw hiding the first bolus, with a random
            # token in an earlier empty patch in the unrestricted long view.
            for draw in range(500):
                a = sample(original, draw)
                b = sample(variants[0], draw)
                if a["masked"][0, -43, 1] and (b["x"][0, -DAY:-48, 0] == -6).any():
                    break
            else:
                self.fail("No suitable mask draw")
            self.assertFalse(torch.equal(a["x"][:, -DAY:], b["x"][:, -DAY:]))
            model = build(original, CONTROL).eval()

            def evaluate(batch):
                model.zero_grad(set_to_none=True)
                point = forward(model, batch)[1].detach()
                parts = losses(model, batch, STATS, CONTROL)
                parts["reconstruction"].backward()
                gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
                self.assertTrue(any(g.count_nonzero() for g in gradients.values()))
                return point, parts["reconstruction"].detach(), gradients

            expected = evaluate(a)
            for other in variants:
                b = sample(other, draw)
                before = {k: b[k].clone() for k in ("x", "observed", "masked", "padding")}
                self.assert_same(a, b)
                torch.testing.assert_close(expected, evaluate(b), atol=0, rtol=0)
                for k, value in before.items():
                    self.assertTrue(torch.equal(value, b[k]))
                _, _, masked, valid = args(b)
                self.assertEqual(int(_event_support(valid[..., 1:], masked[..., 1:], 6).sum()), 7)
                self.assertTrue((view(b)[0, -DAY:-48] == -9).all())
                self.assertTrue((view(b)[0, -48:-24, 1] == -6).all())
                self.assertTrue(torch.equal(view(b)[:, -48:], b["x"][:, -48:]))
            # A change to the hidden amount changes supervision only.
            changed = source.copy()
            changed.loc[0, "bolus"] = 7.
            c = sample(windows(cadence, changed), draw)
            self.assertTrue(torch.equal(view(c), view(a)))
            self.assertNotEqual(reconstruction_loss(*args(a)), reconstruction_loss(*args(c)))
            # An observed change inside the window reaches the forecast.
            changed = source.copy()
            changed.loc[changed.timestamp == ORIGIN, "cbg"] = 155.
            x, y = (sample(windows(cadence, f, False)) for f in (source, changed))
            self.assertFalse(torch.equal(forward(model, x)[1], forward(model, y)[1]))

    def test_availability_first_bin_gaps_and_absent_modality(self):
        for cadence in (5, 15):
            source = frame(cadence).drop(columns="carbInput")
            for augment in (False, True):
                def read(f):
                    return sample(windows(cadence, f, augment), 0)
                base = read(source)
                for stamp in (CUT - NS, CUT):
                    self.assert_same(base, read(add(source, stamp, ORIGIN, bolus=4.)))
                self.assert_same(base, read(add(source, CUT + NS, ORIGIN + NS, bolus=4.)))
                self.assert_same(base, read(add(source, CUT + NS, bolus=4., bolus_gap=True)))
                inside = read(add(source, CUT + NS, ORIGIN, bolus=4.))
                self.assert_same(inside, read(add(source, CUT + NS, bolus=4.)))
                self.assertTrue(inside["observed"][0, -DAY, 1])
                self.assertFalse(args(inside)[2][:, :, 2].any())
                if not augment:
                    self.assertEqual(view(inside)[0, -DAY, 1], 3.)
                    self.assertEqual(view(base)[0, -DAY, 1], -9.)
            # A delayed positive event before the first glucose starts a
            # partial patch. Its local comparison stops at an explicit gap.
            t = CUT + pd.Timedelta(minutes=33)
            f = add(source, t, ORIGIN, bolus=4.)
            f = add(f, t + pd.Timedelta(minutes=15), bolus_gap=True)
            data = windows(cadence, f)
            for draw in range(500):
                batch = sample(data, draw)
                if batch["masked"][0, -DAY+6, 1] and batch["x"][0, -DAY, 2] == -6:
                    break
            else:
                self.fail("No paired channel mask")
            _, _, masked, valid = args(batch)
            self.assertEqual(_event_support(valid[..., 1:], masked[..., 1:], 6)[0, :, 0]
                             .nonzero().flatten().tolist(), [6, 7, 8])
            # The only observation in this patch was hidden. Its supervision
            # survives, but no mask token may reveal its presence.
            self.assertTrue((view(batch)[0, -DAY:-DAY+24] == -9).all())
            self.assertFalse(masked[0, :, 2].any())

    def test_mixed_prefix_changes_across_draws(self):
        # Isolated older CGM readings preserve the eligible-origin list, hence
        # the mask stream. Vary history length within a batch and add a meal
        # before glucose in the retained day for just one row.
        for cadence in (5, 15):
            pairs = []
            for length in (120, 195, 480):
                source = frame(cadence, length)
                if length == 195:
                    source = add(source, CUT + pd.Timedelta(hours=1), ORIGIN, carbInput=32.)
                earlier = source
                for minutes in (7, 83, 520, 3300):
                    stamp = CUT - pd.Timedelta(minutes=minutes)
                    earlier = add(earlier, stamp, cbg=100.+minutes % 60)
                    earlier = add(earlier, stamp, ORIGIN, bolus=minutes % 4 + 1., carbInput=12.)
                a, b = windows(cadence, source), windows(cadence, earlier)
                np.testing.assert_array_equal(a.series[0].origins, b.series[0].origins)
                i = int(a.series[0].origins.searchsorted(ORIGIN.value))
                pairs.extend((a[i, draw], b[i, draw]) for draw in range(8))
            left, right = (default_collate(rows) for rows in zip(*pairs))
            self.assert_same(left, right)

    def test_interpolation_and_jitter(self):
        for cadence in (5, 15):
            source = frame(cadence, 1500)
            base = sample(windows(cadence, source, False))
            for offset in (-120, 0, 120):
                changed = source.copy()
                at = changed.timestamp == CUT
                changed.loc[at, "cbg"] = 195.
                changed.loc[at, ["timestamp", "available_at"]] += pd.Timedelta(seconds=offset)
                cur = sample(windows(cadence, changed, False))
                self.assert_same(base, cur)
            if cadence == 15:
                self.assertTrue(base["interpolated"][0, -DAY:-DAY+2].all())
                self.assertTrue((view(base)[0, -DAY:-DAY+2, 0] == -9.).all())
            first = source.timestamp == CUT + pd.Timedelta(minutes=cadence)
            source.loc[first, ["timestamp", "available_at"]] -= pd.Timedelta(seconds=120)
            source.loc[first, "cbg"] = 161.
            retained = sample(windows(cadence, source, False))
            self.assertAlmostEqual(float(view(retained)[0, -DAY+cadence//5-1, 0]), 6.1, places=5)

    def test_first_hidden_event_is_indistinguishable_but_supervised(self):
        for cadence in (5, 15):
            t = CUT + pd.Timedelta(minutes=33)
            base = frame(cadence, 240-cadence)
            base.loc[0, "bolus"] = 3.
            old = add(base, CUT - pd.Timedelta(minutes=20), cbg=140.)
            for source in (base, old):
                for channel, name in ((1, "bolus"), (2, "carbInput")):
                    absent = windows(cadence, source)
                    present = windows(cadence, add(source, t, ORIGIN, **{name: 4.}))
                    np.testing.assert_array_equal(absent.series[0].origins, present.series[0].origins)
                    for draw in range(100):
                        b = sample(present, draw)
                        if b["masked"][0, -DAY+6, channel]:
                            break
                    else:
                        self.fail("Expected hidden first event")
                    a = sample(absent, draw)
                    self.assertTrue(torch.equal(view(a), view(b)))
                    self.assertTrue((view(b)[0, -DAY:-DAY+24] == -9).all())
                    model = build(present, CONTROL).eval()
                    rec, point, *alarms = forward(model, b)
                    with torch.no_grad():
                        torch.testing.assert_close((rec, point, *alarms), forward(model, a),
                                                   rtol=0, atol=0)
                    pred, target, masked, valid = reconstruction_suffix(b, rec, DAY)
                    # Isolate this one anchor to exclude unrelated gradient paths.
                    anchors = torch.zeros_like(valid)
                    anchors[:, 6, channel] = valid[:, 6, channel]
                    loss = reconstruction_loss(pred, target, masked, anchors)
                    grads = torch.autograd.grad(loss, (rec, model.reconstruction_projector.projector.weight,
                                                       model.missing_token))
                    self.assertNotEqual(grads[0][0, -DAY+6, channel].item(), 0.)
                    for g in grads:
                        self.assertTrue(g.isfinite().all() and g.count_nonzero())
                    seen = sample(windows(cadence, add(source, t, ORIGIN, **{name: 4.}), False))
                    blank = sample(windows(cadence, source, False))
                    self.assertFalse(torch.equal(view(seen), view(blank)))
                    self.assertFalse(torch.equal(forward(model, seen)[1], forward(model, blank)[1]))

    def test_first_partial_glucose_patch_and_visible_zero(self):
        for cadence in (5, 15):
            source = frame(cadence)
            first = source.timestamp.iloc[0]
            source.loc[0, "cbg"] = 100.  # standardized zero
            data = windows(cadence, source)
            with_event = windows(cadence, add(source, first, bolus=1.))
            for draw in range(100):
                hidden = sample(data, draw)
                if hidden["masked"][0, -43, 0] and hidden["x"][0, -43, 1] != -6:
                    break
            else:
                self.fail("Expected hidden glucose with visible event channel")
            self.assertTrue((view(hidden)[0, -48:-24, 0] == -6).all())
            self.assertTrue((view(hidden)[0, -DAY:-48] == -9).all())
            changed = source.copy()
            changed.loc[0, "cbg"] = 165.
            altered = sample(windows(cadence, changed), draw)
            self.assertTrue(torch.equal(view(hidden), view(altered)))
            self.assertFalse(torch.equal(hidden["target"], altered["target"]))
            model = build(data, CONTROL).eval()
            with torch.no_grad():
                torch.testing.assert_close(forward(model, hidden), forward(model, altered),
                                           rtol=0, atol=0)
            self.assertNotEqual(reconstruction_loss(*args(hidden)), reconstruction_loss(*args(altered)))
            pred, target, masked, valid = args(hidden)
            pred.requires_grad_()
            reconstruction_loss(pred, target, masked, valid).backward()
            self.assertNotEqual(pred.grad[0, -43, 0].item(), 0.)
            both = sample(with_event, draw)
            self.assertEqual(view(both)[0, -43, 1].item(), 0.)
            self.assertTrue((view(both)[0, -48:-24, 0] == -6).all())
            glucose = sample(windows(cadence, source, False))
            self.assertEqual(view(glucose)[0, -43, 0].item(), 0.)

    def test_dense_hidden_glucose_keeps_original_masks(self):
        for cadence in (5, 15):
            source = frame(cadence, 1500)
            data = windows(cadence, source)
            full = Windows([Series(data.series[0].record, "train", source,
                                   replace(Settings(), mask_probability=1.))], STATS, augment=True)
            b = sample(full)
            self.assertTrue((view(b)[:, -DAY:, 0] == -6).all())
            self.assertTrue(torch.equal(view(b)[:, -DAY:], b["x"][:, -DAY:]))
            rec, *heads = forward(build(full, CONTROL).eval(), b)
            self.assertTrue(all(t.isfinite().all() for t in (rec, *heads)))
            loss = reconstruction_loss(*reconstruction_suffix(b, rec, DAY))
            grad, = torch.autograd.grad(loss, rec)
            self.assertEqual(grad.count_nonzero(), DAY // (cadence // 5))

    def test_blank_and_interpolated_inputs_cannot_start_history(self):
        # Synthetic encoder edge case without any measured CGM in the suffix.
        b = sample(windows(5, frame(5)))
        b["observed"][:, -DAY:] = False
        b["x"][:, -DAY:] = -6.
        b["x"][0, -DAY:-DAY+3, 0] = 0.
        b["interpolated"][0, -DAY:-DAY+3] = True
        b["x"][0, -DAY+3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        self.assertTrue((view(b) == -9).all())

    def test_visible_zero_event_before_sensor_start(self):
        for cadence in (5, 15):
            for name, channel, amount in (("bolus", 1, 1.), ("carbInput", 2, 10.)):
                source = frame(cadence)
                event = add(source, CUT + pd.Timedelta(minutes=135), ORIGIN, **{name: amount})
                b = sample(windows(cadence, event, False))
                self.assertFalse(b["observed"][0, -DAY:-DAY+48, 0].any())
                self.assertTrue((view(b)[0, -DAY:-DAY+24] == -9).all())
                self.assertEqual(view(b)[0, -DAY+26, channel], 0.)
                absent = sample(windows(cadence, source, False))
                self.assertEqual(view(absent)[0, -DAY+26, channel], -9.)
