"""Generated CPU-only native histories and availability checks."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from architectures.lstms import TidepoolLSTM
from architectures.native_lstm import NativeLSTM
from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, UniformWindowSampler, Windows


SMALL = dict(hidden_dim=16, lstm_layers=2, first_dense_dim=8)


def recording(*, changed=False, role="validation", mask_probability=0.):
    times = pd.date_range("2020-01-01", periods=144, freq="5min")
    frame = pd.DataFrame(dict(timestamp=times, available_at=times,
                              cbg=100. + np.arange(len(times)) % 40,
                              bolus=np.nan, carbInput=np.nan))
    frame.loc[50, "bolus"] = 1.
    frame.loc[80, "carbInput"] = 20.
    # This event occurred before origin 96 but was not available until 98.
    frame.loc[len(frame)] = [times[95], times[98], np.nan, 8. if changed else 2., np.nan]
    if changed:
        frame.loc[97, ["cbg", "bolus", "carbInput"]] = [250., 7., 90.]
    r = Recording("Ohio2018", "generated", role, Path(), Clinical("generated"))
    return Series(r, role, frame, Settings(steps=96, mask_probability=mask_probability))


class NativeLSTMTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(31)

    def test_best_hp_evaluation_defaults(self):
        model = NativeLSTM().eval()
        self.assertEqual((model.lstm.input_size, model.lstm.hidden_size, model.lstm.num_layers),
                         (3, 256, 3))
        self.assertEqual([layer.out_features for layer in (model.fc1, model.fc2, model.fc3, model.fc4)],
                         [512, 256, 128, 24])
        with torch.no_grad():
            self.assertEqual(model(torch.zeros(1, 2280, 3)).shape, (1, 24))

    def test_exact_historical_network_and_context(self):
        reference = TidepoolLSTM(dict(n_features=3, forecast_steps=24, **SMALL)).eval()
        x = torch.randn(3, 96, 3)
        x[:, -24:, 1] = -6.
        x[:, :, 2] = -9.
        for steps in (24, 48, 72, None):
            model = NativeLSTM(history_steps=steps, **SMALL).eval()
            model.load_state_dict(reference.state_dict(), strict=True)
            actual = model(x)
            torch.testing.assert_close(actual, reference(x[:, -(steps or 96):]), rtol=0, atol=0)
            self.assertTrue(torch.isfinite(actual).all())

    def test_origin_invariance_with_frozen_stats(self):
        stats = TrainingStats([recording(role="train")])
        base, changed = recording(), recording(changed=True)
        a, b = Windows([base], stats), Windows([changed], stats)
        index = int(base.origins.searchsorted(base.times[96]))
        x, y = a[index], b[index]
        self.assertNotEqual(x["future"][0], y["future"][0])
        self.assertEqual(x["x"][-2, 1], -9.)
        np.testing.assert_array_equal(x["x"], y["x"])
        self.assertNotEqual(a[index+2]["x"][-4, 1], b[index+2]["x"][-4, 1])
        model = NativeLSTM(**SMALL).eval()
        pred = model(torch.from_numpy(np.stack([x["x"], y["x"]])))
        torch.testing.assert_close(pred[0], pred[1])
        withheld = Windows([base], stats, withhold=["bolus", "carbInput"])
        self.assertTrue((withheld[index]["x"][:, 1:] == -9.).all())

    def test_reference_sampler_without_masking(self):
        s = recording(role="train")
        train = Windows([s], TrainingStats([s]), augment=True)
        sampler = UniformWindowSampler(train, draws=32, seed=42)
        batch = next(iter(DataLoader(train, batch_size=32, sampler=sampler)))
        self.assertFalse(batch["masked"].any())
        self.assertFalse((batch["x"] == -6).any())
        self.assertTrue((batch["x"] == -9).any())
        model = NativeLSTM()
        self.assertEqual(model.history_steps, 72)
        with torch.no_grad():
            self.assertEqual(model(batch["x"]).shape, (32, 24))

    def test_shared_sampler_and_standardized_point_loss(self):
        s = recording(role="train", mask_probability=.6)
        stats = TrainingStats([s])
        train = Windows([s], stats, augment=True)
        sampler = UniformWindowSampler(train, draws=8, seed=42)
        batch = next(iter(DataLoader(train, batch_size=8, sampler=sampler)))
        self.assertTrue((batch["x"][:, -72:] == -6).any())
        model = NativeLSTM(**SMALL)
        prediction = model(batch["x"])
        self.assertEqual(prediction.shape, (8, 24))
        target = (batch["future"] - stats.mean[0]) / stats.scale[0]
        valid = target.isfinite()
        loss = (prediction[valid] - target[valid]).square().mean()
        loss.backward()
        for parameter in (model.lstm.weight_ih_l0, model.fc4.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_invalid_configuration_and_inputs(self):
        for change in (dict(history_steps=0), dict(first_dense_dim=3), dict(lstm_layers=0)):
            with self.assertRaises(ValueError):
                NativeLSTM(**{**SMALL, **change})
        model = NativeLSTM(**SMALL)
        for bad in (torch.zeros(2, 71, 3), torch.zeros(2, 72, 4), torch.zeros(2, 72, 3).long()):
            with self.assertRaises(ValueError):
                model(bad)
