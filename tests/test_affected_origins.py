"""Synthetic comparisons with actual native Windows. No model fitting."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from architectures.native_lstm import NativeLSTM
from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows, STEP
from trainers.affected_origins import affected_origins
from trainers.validation_perturbations import SCENARIOS, validation_view


EVENTS = sorted(s for s in SCENARIOS if not s.startswith("cgm_outage"))
MINUTE = STEP // 5


def series(cadence=5, events=(), gaps=(), *, n=123, jitter=False, role="validation", steps=96):
    t = np.arange(n) * cadence * MINUTE
    if jitter:
        t[1::4] += MINUTE
        t[2::4] -= MINUTE
    rows = [dict(timestamp=x, available_at=x, cbg=100. + i % 15) for i, x in enumerate(t)]
    for name, when, delay, value in events:
        rows.append(dict(timestamp=when, available_at=when+delay, **{name: value}))
    for name, when in gaps:
        rows.append(dict(timestamp=when, available_at=when, **{name+"_gap": True}))
    frame = pd.DataFrame(rows)
    for col in ("timestamp", "available_at"):
        frame[col] = pd.to_datetime(frame[col], unit="ns", utc=True)
    for col in ("bolus_gap", "carbInput_gap"):
        if col in frame:
            frame[col] = frame[col].eq(True)
    dataset = "Ohio2018" if cadence == 5 else "AI4Food"
    r = Recording(dataset, "synthetic", "v", Path(), Clinical(dataset, "type1"))
    return Series(r, role, frame, Settings(steps=steps))


def windows(*parts):
    stats = TrainingStats.from_state(dict(mean=[100., 1., 10.], scale=[10., 1., 5.],
                                          count=[100, 10, 10], tokens=[]))
    return Windows(parts, stats)


class MaskTests(unittest.TestCase):
    def parity(self, data, scenario, history=None, seed=42):
        view, actual = affected_origins(data, scenario, seed=seed, history_steps=history)
        reference = validation_view(data, scenario, seed=seed)
        k = history or data.cfg.steps
        self.assertEqual(view.scenario, scenario)
        self.assertEqual(view.scenario_seed, seed)
        self.assertEqual(actual.dtype, np.bool_)
        self.assertEqual(len(view), len(data))
        expected = [not np.array_equal(data[i]["x"][-k:], reference[i]["x"][-k:])
                    for i in range(len(data))]
        np.testing.assert_array_equal(actual, expected)
        return actual

    def test_two_cadences_jitter_gaps_delays_and_thinning(self):
        rng = np.random.default_rng(42)
        events = [(name, int(i)*MINUTE, int(rng.integers(0, 60))*MINUTE, 3.)
                  for name in ("bolus", "carbInput") for i in rng.integers(-60, 640, 22)]
        gaps = [("bolus", 103*MINUTE), ("carbInput", 268*MINUTE)]
        data = windows(series(5, events, gaps, jitter=True), series(15, events, gaps, jitter=True))
        for scenario in EVENTS:
            for history in (None, 72):
                self.parity(data, scenario, history, seed=43)

    def test_empty_absent_and_padding_only(self):
        for data in (windows(series()), windows(series(events=[("bolus", -2*STEP, 0, 0.)]))):
            for scenario in EVENTS:
                self.assertFalse(affected_origins(data, scenario)[1].any())
        data = windows(series(events=[("bolus", -STEP, 0, 1.)], gaps=[("bolus", -STEP)]))
        self.assertFalse(self.parity(data, "no_bolus").any())
        view, _ = affected_origins(data, "no_bolus")
        self.assertFalse(np.array_equal(data[0]["padding"], view[0]["padding"]))

    def test_right_closed_history_and_availability(self):
        data = windows(series(events=[("carbInput", 28*STEP, 2*STEP, 10.)], n=135))
        t = data.series[0].origins
        removed = self.parity(data, "no_meals", 72)
        np.testing.assert_array_equal(removed, (t >= 30*STEP) & (t < 100*STEP))
        delayed = self.parity(data, "meal_delay_30")
        np.testing.assert_array_equal(delayed, (t >= 30*STEP) & (t < 36*STEP))

    def test_same_slot_rounding_and_gaps(self):
        # A delayed tiny contribution leaves the rounded scaled total unchanged.
        events = [("carbInput", 30*STEP, 0, 100.), ("carbInput", 30*STEP, 8*STEP, 1e-10),
                  ("bolus", 31*STEP, 0, 1.), ("bolus", 31*STEP, STEP, 2.)]
        data = windows(series(events=events, gaps=[("bolus", 31*STEP-1)]))
        delayed = self.parity(data, "meal_delay_30")
        self.assertEqual(int(delayed.sum()), 6)
        self.assertFalse(self.parity(data, "no_bolus").any())
        self.parity(data, "bolus_thin_50")

    def test_lstm_eval_reuse_preserves_original_batches(self):
        data = windows(series(events=[("carbInput", 51*STEP, 0, 20.)]))
        view, mask = affected_origins(data, "meal_delay_30", history_steps=72)
        self.addCleanup(torch.random.default_generator.set_state, torch.random.default_generator.get_state())
        with torch.inference_mode():
            model = NativeLSTM(hidden_dim=8, lstm_layers=1, first_dense_dim=16).eval()
            self.assertTrue(all(b.track_running_stats for b in (model.bn1, model.bn2, model.bn3)))
            for start in range(0, len(data), 16):
                indices = range(start, min(start+16, len(data)))
                def run(ds):
                    return model(torch.from_numpy(np.stack([ds[i]["x"] for i in indices])))
                full = run(view)
                reused = full if mask[start:start+16].any() else run(data)
                torch.testing.assert_close(full, reused, rtol=0, atol=0)

    def test_reject_other_scopes(self):
        data = windows(series())
        for source, scenario, steps in ((data, "cgm_outage_30", None), (data, "no_events", 0),
                                        (data, "no_bolus", 97), (data, "unknown", None),
                                        (validation_view(data, "no_meals"), "no_events", None),
                                        (windows(series(role="train")), "no_events", None)):
            with self.assertRaises(ValueError):
                affected_origins(source, scenario, history_steps=steps)

    def test_delayed_beyond_history_and_gap_boundary(self):
        data = windows(series(events=[("bolus", 25*STEP, 72*STEP, 2.),
                                      ("carbInput", 28*STEP, 0, 10.)],
                              gaps=[("carbInput", 27*STEP)]))
        self.assertFalse(self.parity(data, "no_bolus", 72).any())
        self.assertTrue(self.parity(data, "no_meals", 72).any())
        data.series[0].origins = data.series[0].origins[::-1]
        with self.assertRaises(ValueError):
            affected_origins(data, "no_events")
