"""Vectorized last 24 glucose slots for the frozen native linear controls."""
import numpy as np
import torch

from data.windows import nearest, STEP
from trainers.native_run import validation_scenario


def glucose_batches(data, batch_size, *, with_origins=False):
    if validation_scenario(data) is not None:
        raise ValueError("Use standard Windows indexing for validation scenarios")
    cfg = data.cfg
    if data.augment or data.withhold or cfg.steps < 25 or cfg.target_seconds >= 150:
        raise ValueError("Require deterministic history and unique target matching")
    mean, scale = data.stats.mean[0], data.stats.scale[0]
    for s in data.series:
        for start in range(0, len(s.origins), batch_size):
            t = s.origins[start:start + batch_size, None]
            grid = t + STEP * np.arange(-24, 1, s.cadence)
            ix = nearest(s.times, grid, cfg.jitter_seconds * 1e9)
            values = np.where(ix >= 0, s.values[ix], np.nan)
            if s.cadence == 3:
                # The reading at -120 min can inform the two oldest lags.
                stamps = s.times[ix]
                delta = np.diff(stamps, axis=1)
                valid = (np.abs(delta - 3 * STEP) <= cfg.jitter_seconds * 1e9)
                x = np.full((len(t), 25), np.nan)
                x[:, ::3] = values
                for step in (1, 2):
                    frac = (grid[:, :-1] + STEP * step - stamps[:, :-1]) / np.where(valid, delta, 1)
                    x[:, step::3] = np.where(valid, values[:, :-1] + frac * np.diff(values, axis=1), np.nan)
            elif s.cadence == 1:
                x = values
            else:
                raise ValueError("Unexpected cadence")
            x = ((x[:, 1:] - mean) / scale).astype('f')
            if np.any((x == -9) | (x == -6)):
                raise ValueError("Sentinel collision")
            x = np.where(np.isfinite(x), x, -9.)
            future = t + STEP * np.arange(1, 25)
            target = nearest(s.times, future, cfg.target_seconds * 1e9)
            y = np.where(target >= 0, s.values[target], np.nan).astype('f')
            batch = dict(x=torch.from_numpy(x[:, :, None]), future=torch.from_numpy(y),
                         person=[s.record.person] * len(t), cohort=[s.cohort] * len(t))
            if with_origins:
                offset = np.where(target >= 0, (s.times[target] - future) / 1e9, np.nan).astype("f")
                batch.update(origin=torch.from_numpy(t[:, 0].copy()), offsets=torch.from_numpy(offset),
                             dataset=[s.record.dataset] * len(t), visit=[s.record.visit] * len(t))
            yield batch
