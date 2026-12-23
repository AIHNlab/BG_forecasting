"""Streaming participant and cohort metrics in physical units."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from data.windows import HORIZONS


def alarm_losses(logits, future, *, high):
    """One-hour soft target on measured values only, retaining the legacy rule."""
    y = future[:, :12]
    valid = y.isfinite()
    event = ((y > 180) if high else (y < 70)) & valid
    sustained = event.unfold(1, 3, 1).all(-1).any(1)
    fraction = event.sum(1) / valid.sum(1).clamp_min(1)
    target = torch.where(sustained, 1., fraction)
    use = valid.any(1)
    return F.binary_cross_entropy_with_logits(logits.flatten()[use], target[use], reduction="none")


class Metrics:
    """Pool visits first. Equal participant, cohort, then horizon weights."""

    def __init__(self):
        self.rows = defaultdict(lambda: np.zeros((3, 3)))
        self.alarms = np.zeros(3)

    def add(self, batch, prediction, logits=None):
        # Broadcasting and zip must never silently change forecast support.
        future = batch["future"]
        if (future.ndim != 2 or future.shape[1] != 24 or prediction.shape != future.shape
                or any(isinstance(batch[key], (str, bytes)) or len(batch[key]) != len(future)
                       for key in ("cohort", "person"))):
            raise ValueError("Misaligned forecast batch")
        if logits is not None:
            if (not isinstance(logits, (list, tuple)) or len(logits) != 2
                    or any(x.ndim == 0 or x.size(0) != len(future) or x.numel() != len(future)
                           for x in logits)):
                raise ValueError("Misaligned alarm batch")
            high, low = [alarm_losses(x, future, high=i == 0) for i, x in enumerate(logits)]
        columns = [h - 1 for h in HORIZONS]
        y = batch["future"][:, columns].double()
        pred = prediction[:, columns].double()
        if not pred.isfinite().all():
            raise ValueError("Nonfinite forecast")
        keep = y.isfinite()
        error = (pred - y).masked_fill(~keep, 0.)
        values = torch.stack((error.square(), error.abs(), keep), 1).detach().cpu().numpy()
        for key, row in zip(zip(batch["cohort"], batch["person"]), values):
            self.rows[key] += row
        if logits is not None:
            self.alarms += (high.sum().item(), low.sum().item(), high.numel())

    def report(self, expected):
        groups = defaultdict(list)
        for (cohort, _), row in self.rows.items():
            groups[cohort].append(row)
        if not groups or set(groups) != set(expected):
            raise ValueError("Missing or unexpected cohort")
        details = {}
        for name, group in sorted(groups.items()):
            sq, absolute, counts = np.stack(group, axis=1)
            n = (counts > 0).sum(0)
            if (n == 0).any():
                raise ValueError(f"Missing measured horizon in {name}")
            divisor = counts.clip(min=1)
            details[name] = dict(rmse=(np.sqrt(sq / divisor).sum(0) / n).tolist(),
                                 mae=((absolute / divisor).sum(0) / n).tolist(),
                                 people=n.tolist(), windows=counts.sum(0).astype(int).tolist())
        horizons = np.mean([v["rmse"] for v in details.values()], axis=0)
        return dict(score=float(horizons.mean()), rmse=horizons.tolist(), cohorts=details,
                    alarm_bce=(self.alarms[:2]/self.alarms[2]).tolist() if self.alarms[2] else None)
