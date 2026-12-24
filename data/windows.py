"""Causal native windows shared by neural and linear forecasts."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, Sampler

from data.partitions import HOLDOUT

STEP = 300_000_000_000  # five minutes in nanoseconds
HORIZONS = (6, 12, 24)
CHANNELS = ("cbg", "bolus", "carbInput")


@dataclass(frozen=True)
class Settings:
    steps: int = 2280  # 2304 original slots less 24 forecast slots
    patch: int = 24
    jitter_seconds: float = 120.
    target_seconds: float = 120.
    mask_probability: float = .1
    stride: int = 1
    seed: int = 42

    def __post_init__(self):
        if self.steps < 24 or self.patch < 1 or self.steps % self.patch or self.stride < 1:
            raise ValueError("Require complete patches and at least two hours")
        if not (0 <= self.jitter_seconds < 150 and 0 <= self.target_seconds <= 150):
            raise ValueError("Invalid matching tolerance")
        if not (0 <= self.mask_probability <= 1):
            raise ValueError("Invalid masking probability")


def nearest(times, desired, tolerance):
    """Closest source index or -1. Earlier wins ties."""
    if not len(times):
        return np.full(desired.shape, -1, dtype=int)
    right = times.searchsorted(desired)
    left = np.maximum(right - 1, 0)
    right = np.minimum(right, len(times) - 1)
    pick = np.where(abs(times[left] - desired) <= abs(times[right] - desired), left, right)
    return np.where(abs(times[pick] - desired) <= tolerance, pick, -1)


def _ticks(series):
    return pd.DatetimeIndex(series).as_unit("ns").asi8


def cohort(dataset):
    return "Ohio" if dataset in {"Ohio2018", "Ohio2020"} else dataset


class Series:
    """One visit in one partition. No scaling or window materialization here."""

    def __init__(self, record, partition, frame, settings):
        self.record, self.partition, self.cfg = record, partition, settings
        self.cohort = cohort(record.dataset)
        self.cadence = record.cadence // 5
        frame = frame.sort_values("timestamp", kind="stable")
        self.tz = frame.timestamp.dt.tz
        ts = _ticks(frame.timestamp)
        avail = _ticks(frame.get("available_at", frame.timestamp))
        if frame.timestamp.isna().any() or np.any(avail < ts):
            raise ValueError("Missing or inconsistent availability")
        # The native sources timestamp CGM at observation. Reject delayed CGM
        # until there is an explicit policy for late or corrected readings.
        measured = frame.cbg.gt(0) & np.isfinite(frame.cbg)
        if np.any(avail[measured] != ts[measured]):
            raise ValueError("Delayed CGM requires explicit alignment")
        glucose = frame.loc[measured, ["timestamp", "cbg"]].drop_duplicates()
        conflict = glucose.timestamp.duplicated(keep=False)
        self.conflicts = glucose.loc[conflict, "timestamp"].nunique()
        glucose = glucose.loc[~conflict]
        self.times = _ticks(glucose.timestamp)
        self.values = glucose.cbg.to_numpy(dtype=np.float64)
        self.events = {}
        for name in CHANNELS[1:]:
            if name in frame:
                valid = (frame[name].gt(0) & np.isfinite(frame[name])).to_numpy()
                self.events[name] = (ts[valid], avail[valid], frame[name].to_numpy(float)[valid])
        # Optional, explicitly documented outages for a channel. Ordinary
        # unreported slots must remain in the local event comparison.
        self.gaps = {}
        for c in CHANNELS[1:]:
            if c + "_gap" in frame:
                gap = frame[c + "_gap"].fillna(False).to_numpy(bool)
                # Packed gaps store onset alone. A later report must never
                # erase a covariate at an earlier forecast origin.
                if np.any(avail[gap] != ts[gap]):
                    raise ValueError("Delayed outage requires explicit alignment")
                self.gaps[c] = ts[gap]
        # An event entered later cannot reveal the start of a recording.
        # Only events preceding the first CGM can change left padding.
        early = sorted((a, t) for times, available, _ in self.events.values()
                       for t, a in zip(times, available) if len(self.times) and t < self.times[0])
        self.starts = np.array([a for a, t in early], dtype=np.int64)
        self.start = np.minimum.accumulate([self.times[0]] + [t for a, t in early]) if len(self.times) else []
        self.origins = self._origins()

    def _origins(self):
        # Use measured CGM only. No future target is consulted for eligibility.
        ok = np.ones(len(self.times), dtype=bool)
        for lag in range(self.cadence, 24, self.cadence):
            ix = nearest(self.times, self.times - lag * STEP, self.cfg.jitter_seconds * 1e9)
            ok &= (ix >= 0) & (self.times[ix] > self.times - 24 * STEP)
        return self.times[ok][::self.cfg.stride]

    def targets(self, origin):
        desired = origin + STEP * np.arange(1, 25)
        ix = nearest(self.times, desired, self.cfg.target_seconds * 1e9)
        # One reading cannot label two adjacent horizons at the tolerance limit.
        repeated = (ix[1:] == ix[:-1]) & (ix[1:] >= 0)
        if repeated.any():
            for i in np.flatnonzero(repeated):
                if i + 2 in HORIZONS and i + 1 not in HORIZONS:
                    ix[i] = -1
                else:
                    ix[i+1] = -1
        y = np.full(24, np.nan)
        offsets = np.full(24, np.nan)
        valid = ix >= 0
        y[valid] = self.values[ix[valid]]
        offsets[valid] = (self.times[ix[valid]] - desired[valid]) / 1e9
        return y, offsets

    def inputs(self, origin, hidden):
        at = self.times.searchsorted(origin)
        if at == len(self.times) or self.times[at] != origin:
            raise ValueError("Require a measured forecast origin")
        grid = origin + STEP * np.arange(1 - self.cfg.steps, 1)
        raw = np.full((len(grid), 3), np.nan)
        native = np.arange(len(grid)-1, -1, -self.cadence)[::-1]
        ix = nearest(self.times, grid[native], self.cfg.jitter_seconds * 1e9)
        has = ix >= 0
        raw[native[has], 0] = self.values[ix[has]]
        start = self.start[self.starts.searchsorted(origin, side="right")]
        padding = (grid < start) & np.isnan(raw[:, 0])
        hidden = hidden.copy()
        hidden[padding] = False
        for j, name in enumerate(CHANNELS[1:], 1):
            if name not in self.events:
                hidden[:, j] = False
                continue
            ts, avail, amounts = self.events[name]
            lo, hi = ts.searchsorted([grid[0] - STEP, origin], side="right")
            keep = avail[lo:hi] <= origin
            slots = len(grid) - 1 - (origin - ts[lo:hi][keep]) // STEP
            totals = np.bincount(slots, weights=amounts[lo:hi][keep], minlength=len(grid))
            raw[:, j] = np.where(totals > 0, totals, np.nan)
            if name in self.gaps:
                gaps = self.gaps[name]
                outage = gaps.searchsorted(grid, side="right") > gaps.searchsorted(grid-STEP, side="right")
                hidden[outage, j] = False
                raw[outage, j] = np.nan

        observed = np.isfinite(raw)
        visible = raw.copy()
        visible[hidden] = np.nan
        if self.cadence == 3:
            # Only interpolate between consecutive, visible native readings.
            times = self.times[ix]
            present = np.isfinite(visible[native, 0])
            pairs = present[1:] & present[:-1]
            pairs &= abs(np.diff(times) - 3 * STEP) <= self.cfg.jitter_seconds * 1e9
            idx = np.flatnonzero(pairs)
            for step in (1, 2):
                use = idx[~hidden[native[idx] + step, 0]]
                left = native[use]
                fraction = (grid[left+step] - times[use]) / (times[use+1] - times[use])
                visible[left+step, 0] = raw[left, 0] + fraction * (raw[left+3, 0] - raw[left, 0])
        return visible, raw, observed, hidden, padding


class TrainingStats:
    """Fit only on raw training observations, once per partition, before masking."""

    def __init__(self, training):
        scalers = [StandardScaler() for _ in CHANNELS]
        support = set()
        for series in training:
            if series.partition != "train" or series.record.dataset in HOLDOUT:
                raise ValueError("Scalers and token vocabulary require training records")
            if not len(series.origins):
                continue
            scalers[0].partial_fit(series.values[:, None])
            for j, name in enumerate(CHANNELS[1:], 1):
                if name in series.events:
                    _, available, x = series.events[name]
                    x = x[available <= series.times[-1]]
                    if x.size:
                        scalers[j].partial_fit(x[:, None])
            for stamp in (series.origins[0], series.origins[-1]):
                fields = series.record.clinical.tokens(pd.Timestamp(stamp, tz=series.tz))
                for name, value in fields.items():
                    if name in ("age", "bmi"):
                        value = name if value != -1 else "unknown_" + name
                    support.add(value)
        self.count = np.array([getattr(s, "n_samples_seen_", 0) for s in scalers])
        if self.count[0] == 0:
            raise ValueError("No usable training CGM")
        self.mean = np.array([s.mean_[0] if n else 0. for s, n in zip(scalers, self.count)])
        self.scale = np.array([s.scale_[0] if n else 1. for s, n in zip(scalers, self.count)])
        self.support = sorted(support)

    @classmethod
    def from_state(cls, state):
        """Use saved preprocessing for inference, without seeing training data."""
        stats = cls.__new__(cls)
        stats.mean = np.asarray(state["mean"], dtype=float)
        stats.scale = np.asarray(state["scale"], dtype=float)
        stats.count = np.asarray(state["count"], dtype=int)
        stats.support = list(state["tokens"])
        if (any(x.shape != (3,) for x in (stats.mean, stats.scale, stats.count))
                or not np.all(np.isfinite(stats.mean)) or not np.all(np.isfinite(stats.scale))
                or np.any(stats.scale <= 0) or stats.count[0] < 1):
            raise ValueError("Invalid training scaler state")
        return stats

    def state(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(),
                    count=self.count.tolist(), tokens=self.support)


class UniformWindowSampler(Sampler):
    """Read fixed-size chunks of a continuous stream of shuffled pool passes.

    A validation boundary never resets the shuffle. The pass and offset are
    derived from the absolute draw number, so replay can start at any epoch.
    A single integer permutation is cached without materializing windows.
    """

    def __init__(self, train, *, draws, seed):
        if train.partition != "train" or not train.augment or train.cfg.stride != 1:
            raise ValueError("Uniform training requires all eligible training windows at stride 1")
        if type(draws) is not int or draws < 1 or not len(train):
            raise ValueError("A nonempty pool and positive integer draw count are required")
        self.size = len(train)
        self.draws = draws
        self.seed = seed
        self.epoch = 0
        self.skip = 0
        self._pass = None
        self._order = None

    def set_epoch(self, epoch, *, skip=0):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative integer epoch")
        if type(skip) is not int or not 0 <= skip < self.draws:
            raise ValueError("Invalid draw offset")
        self.epoch, self.skip = epoch, skip

    def __len__(self):
        return self.draws - self.skip

    def __iter__(self):
        pool_pass, offset = divmod(self.epoch * self.draws + self.skip, self.size)
        remaining = self.draws - self.skip
        while remaining:
            if self._pass != pool_pass:
                dtype = np.int32 if self.size <= np.iinfo(np.int32).max else np.int64
                order = np.arange(self.size, dtype=dtype)
                # Keep ordering independent of the per-window mask RNG.
                stream = np.random.SeedSequence(self.seed, spawn_key=(pool_pass,))
                np.random.default_rng(stream).shuffle(order)
                self._order, self._pass = order, pool_pass
            count = min(remaining, self.size - offset)
            for index in self._order[offset:offset + count]:
                yield int(index), pool_pass
            remaining -= count
            offset = 0
            pool_pass += 1


class Windows(Dataset):
    """Index measured origins, drawing repeatable masks only during training."""

    def __init__(self, series, stats, *, augment=False, withhold=()):
        self.series = [s for s in series if len(s.origins)]
        if not self.series or len({s.partition for s in self.series}) != 1:
            raise ValueError("Require one nonempty partition")
        self.partition = self.series[0].partition
        self.cfg = self.series[0].cfg
        if any(s.cfg != self.cfg for s in self.series):
            raise ValueError("Mixed window settings")
        if augment and self.partition != "train":
            raise ValueError("Random masks are training only")
        self.ends = np.cumsum([len(s.origins) for s in self.series])
        self.stats, self.augment, self.epoch = stats, augment, 0
        if "cbg" in withhold:
            raise ValueError("Withholding is restricted to event inputs")
        self.withhold = [CHANNELS.index(k) for k in withhold]

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        # Only the training sampler supplies a shuffle pass. Direct indexing
        # and sequential evaluation still take ordinary integer indices.
        index, pool_pass = index if isinstance(index, tuple) else (index, self.epoch)
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = self.ends.searchsorted(index, side="right")
        s = self.series[i]
        t = s.origins[index - (self.ends[i-1] if i else 0)]
        cfg = self.cfg
        hidden = np.zeros((cfg.steps, 3), dtype=bool)
        if self.augment:
            rng = np.random.default_rng([cfg.seed, pool_pass, index])
            patches = rng.random((cfg.steps // cfg.patch, 3)) < cfg.mask_probability
            hidden = np.repeat(patches, cfg.patch, axis=0)
        visible, raw, observed, masked, padding = s.inputs(t, hidden)
        stats = self.stats
        present = np.isfinite(visible)
        present[:, self.withhold] = False
        scaled = ((visible - stats.mean) / stats.scale).astype("f")
        if np.any(present & ((scaled == -6.) | (scaled == -9.))):
            raise ValueError("Standardized input collides with a reserved sentinel")
        x = np.where(present, scaled, -9.)
        # Use the full patch mask for the model, including blanks. Local
        # supervision windows must never be visible in the encoder input.
        model_mask = hidden.copy()
        # A patch with a padded prefix must still get the mask token at
        # its first slot. Fully padded patches stay missing.
        real_patch = (~padding).reshape(-1, cfg.patch).any(1)
        model_mask[~real_patch.repeat(cfg.patch)] = False
        model_mask[:, self.withhold] = False
        x[model_mask] = -6.
        masked[:, self.withhold] = False
        if (observed[:, stats.count == 0]).any():
            raise ValueError("Missing training scaler for an observed channel")
        target = (np.nan_to_num(raw) - stats.mean) / stats.scale
        future, offsets = s.targets(t)
        row = dict(x=x.astype("f"), target=target.astype("f"), observed=observed,
                    masked=masked, padding=padding, interpolated=present[:, 0] & ~observed[:, 0],
                    future=future.astype("f"), offsets=offsets.astype("f"),
                    origin=int(t), cohort=s.cohort, person=s.record.person, visit=s.record.visit,
                    metadata=s.record.clinical.tokens(pd.Timestamp(t, tz=s.tz)))
        if self.augment:
            # Random mask tokens can depend on events before sensor start.
            # A leading gap after sensor start is not padding. A jittered
            # first reading may also align just before its raw timestamp.
            first = cfg.steps - 1 - (int(t) - int(s.times[0])) // STEP
            if first > 0:
                first = min(first, int(observed[:, 0].argmax()))
            row["pre_cgm_patches"] = max(0, first) // cfg.patch
        return row
