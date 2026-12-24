"""Generated CPU batches through the legacy six-output evaluation path."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from architectures.iTransformerMasked import Model
from trainers.exp_long_term_forecasting import Exp_Long_Term_Forecast, PeriodicityReshape


class Scale:
    def __init__(self, factors):
        self.scale_ = np.array(factors, dtype=np.float32)

    def inverse_transform(self, values):
        return values * self.scale_ + 100


class SixHeads(torch.nn.Module):
    broken = None

    def forward(self, x, *args, return_variance, metadata):
        assert return_variance and not self.training and not torch.is_grad_enabled()
        row = metadata["row"][:, None]
        p = row * 10 + torch.arange(4)
        heads = [x, p, p + 1, (p + 2).square(), row / 10, -row / 5]
        if self.broken is not None:
            heads[self.broken] = heads[self.broken][:1]
        return tuple(heads)


def sample(row):
    history = torch.arange(24).reshape(8, 3).float() + row
    truth = row * 10 + torch.arange(4).float() + 3
    history[0, row % 3] = -9
    truth[row % 4] = -8 if row % 2 else -9
    return history.clone(), history, truth, {"row": row}


class LegacyFinalBatchTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.exp = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
        self.exp.device = "cpu"
        self.exp.args = SimpleNamespace(data="custom", features="M", use_amp=False,
                                        pred_len=12, seq_len=12, label_len=4, forecast_steps=4,
                                        n_features=3, patch_size=4, d_model=16, n_heads=8,
                                        e_layers=1, d_ff=32, activation="gelu", factor=1,
                                        dropout=0., embed="timeF", freq="h", use_norm=False,
                                        include_metadata=True, reconstruction=True, output_attention=False)
        self.exp.model = SixHeads()
        self.exp.periodicity_reshape = PeriodicityReshape(4)
        self.exp.hyper_calibrator = self.exp.hypo_calibrator = None

    def evaluate(self, loader):
        return self.exp.test(loader, test=0, scaler=Scale([2]), scaler_input=Scale([2, 3, 4]))

    def test_order_values_and_measured_support(self):
        self.exp.hyper_calibrator = SimpleNamespace(calibrate=lambda p: p / 2)
        self.exp.hypo_calibrator = SimpleNamespace(calibrate=lambda p: p / 3)
        for size, batch in ((8, 4), (7, 4), (5, 4), (4, 4), (3, 4), (1, 4), (3, 1)):
            with self.subTest(size=size, batch=batch):
                rows = np.array([6, 2, 4, 1, 7, 3, 0, 5][:size])
                items = [sample(int(i)) for i in rows]
                result = self.evaluate(DataLoader(items, batch_size=batch))
                points, truth, means, stds, high, low, histories = result
                pred = rows[:, None] * 10 + np.arange(4)
                actual = np.stack([y.numpy() for _, _, y, _ in items])
                past = np.stack([h.numpy() for _, h, _, _ in items])
                actual[actual < 0] = np.nan
                past[past < 0] = np.nan
                np.testing.assert_array_equal(points, (pred * 2 + 100)[..., None])
                np.testing.assert_array_equal(means, (pred * 2 + 102)[..., None])
                np.testing.assert_array_equal(stds, (pred * 2 + 4)[..., None])
                np.testing.assert_array_equal(truth, (actual * 2 + 100)[..., None])
                np.testing.assert_array_equal(histories, past * [2, 3, 4] + 100)
                np.testing.assert_allclose(high, 1 / (1 + np.exp(-rows / 10)) / 2, rtol=1e-6)
                np.testing.assert_allclose(low, 1 / (1 + np.exp(rows / 5)) / 3, rtol=1e-6)

    def test_empty_loader(self):
        result = self.evaluate(DataLoader([], batch_size=4))
        self.assertEqual([x.shape for x in result], [(0, 4, 1)] * 4 + [(0,), (0,), (0, 8, 3)])

    def test_actual_gaussian_model_singleton(self):
        self.exp.model = Model(self.exp.args)
        with torch.no_grad():
            head = self.exp.model.variance_projector.projector
            head.weight.zero_()
            head.bias.fill_(1.)
        items = [sample(i) for i in (2, 0, 1)]
        single = self.evaluate(DataLoader(items, batch_size=1))
        mixed = self.evaluate(DataLoader(items, batch_size=2))
        self.assertEqual(single[0].shape, (3, 4, 1))
        self.assertEqual(single[4].shape, (3,))
        for a, b in zip(single, mixed):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

    def test_bad_head_or_target_cannot_be_truncated(self):
        batch = next(iter(DataLoader([sample(1), sample(0)], batch_size=2)))
        for field in range(6):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.exp.model.broken = field
                self.evaluate([batch])
        self.exp.model.broken = None
        for field in (1, 2):
            changed = list(batch)
            changed[field] = changed[field][:1]
            with self.subTest(target=field), self.assertRaises(ValueError):
                self.evaluate([changed])
        self.exp.hyper_calibrator = SimpleNamespace(calibrate=lambda p: np.repeat(p, 2, axis=1))
        with self.assertRaises(ValueError):
            self.evaluate([batch])

    def test_alarm_count_errors_cannot_cancel_across_batches(self):
        sizes = iter((1, 3, 2))
        self.exp.hypo_calibrator = SimpleNamespace(
            calibrate=lambda p: np.zeros((next(sizes), 1)))
        loader = DataLoader([sample(i) for i in range(6)], batch_size=2)
        with self.assertRaises(ValueError):
            self.evaluate(loader)
