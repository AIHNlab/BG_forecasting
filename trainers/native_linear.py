"""Matched 24-lag ordinary least squares, pooled and within source."""
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.partitions import HOLDOUT
from data.windows import Windows
from trainers.native_run import validation_scenario
from trainers.native_metrics import Metrics
from trainers.linear_batches import glucose_batches


def _batches(data, batch_size):
    if (validation_scenario(data) is None and data.cfg.steps >= 25
            and data.cfg.target_seconds < 150):
        return glucose_batches(data, batch_size)
    return DataLoader(data, batch_size=batch_size)


def _design(batch):
    # The first two lags may be missing at the left edge of a 15-min history.
    # Keep the same eligible origins and substitute the training mean.
    x = batch["x"][:, -24:, 0].double().numpy()
    missing = x == -9
    return np.column_stack((np.ones(len(x)), np.where(missing, 0., x))), int(missing.sum())


class _QR:
    """Compress each block by QR without forming ill-conditioned normal equations."""

    def __init__(self):
        self.r = [np.empty((0, 26)) for _ in range(24)]

    def update(self, x, y):
        for i, target in enumerate(y.T):
            use = np.isfinite(target)
            if use.any():
                block = np.column_stack((x[use], target[use]))
                self.r[i] = np.linalg.qr(np.vstack((self.r[i], block)), mode="r")

    def weights(self):
        # Ignore directions below float32 interpolation precision across 24 lags.
        self.ranks = [0] * 24
        weights = np.full((25, 24), np.nan)
        for i, r in enumerate(self.r):
            if r.size:
                coef, _, rank, _ = np.linalg.lstsq(r[:, :-1], r[:, -1], rcond=1e-6)
                weights[:, i] = coef
                self.ranks[i] = int(rank)
        return weights


class Linear:
    def __init__(self, train, batch_size=4096):
        if (validation_scenario(train) is not None or train.partition != "train"
                or train.withhold or any(s.partition != "train" or s.cohort in HOLDOUT
                                         or s.record.dataset in HOLDOUT for s in train.series)):
            raise ValueError("Linear fits require unmodified development training data")
        self.stats = train.stats.state()
        self.cfg = train.cfg
        self.filled = 0
        fits = defaultdict(_QR)
        clean = Windows(train.series, train.stats)
        for batch in _batches(clean, batch_size):
            x, filled = _design(batch)
            self.filled += filled
            y = batch["future"].double().numpy()
            fits["global"].update(x, y)
            names = np.asarray(batch["cohort"])
            for name in set(names):
                use = names == name
                fits[name].update(x[use], y[use])
        self.weights = {name: fit.weights() for name, fit in fits.items()}
        self.diagnostics = {
            name: dict(ranks=fit.ranks, max_abs_slope=float(np.nanmax(np.abs(self.weights[name][1:]))))
            for name, fit in fits.items()}

    def evaluate(self, data, batch_size=4096):
        if (data.partition == "train" or data.augment or data.withhold or
                data.stats.state() != self.stats or self.cfg != data.cfg):
            raise ValueError("Require matching deterministic evaluation data")
        metrics = defaultdict(Metrics)
        expected = {s.cohort for s in data.series}
        filled = 0
        for batch in _batches(data, batch_size):
            x, count = _design(batch)
            filled += count
            pred = x @ self.weights["global"]
            metrics["global"].add(batch, torch.from_numpy(pred))
            mean, scale = data.stats.mean[0], data.stats.scale[0]
            persistence = (batch["x"][:, -1, 0] * scale + mean).unsqueeze(1).expand(-1, 24)
            metrics["persistence"].add(batch, persistence)
            if data.partition != "holdout":
                for name in set(batch["cohort"]):
                    if name in HOLDOUT or name not in self.weights:
                        raise ValueError("Missing development model")
                    keep = np.flatnonzero(np.asarray(batch["cohort"]) == name)
                    pred[keep] = x[keep] @ self.weights[name]
                metrics["local"].add(batch, torch.from_numpy(pred))
        return dict(filled_lags=filled, **{k: m.report(expected) for k, m in metrics.items()})
