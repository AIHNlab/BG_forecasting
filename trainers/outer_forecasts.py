"""Internal CPU pairing only. No authorization, source loading or model selection.

A trusted caller must first verify the frozen split, settings, scaler, source
content/visit manifest and checkpoint independently, and keep Windows immutable.
Pass the manifest's eligible visit keys to _OuterRows, separately for each
partition. Feed _participant_stats(rows, pairs) CPU batches from DataLoader(rows)
or glucose_batches(..., with_origins=True), with 24 predictions in mg/dL.
Returned participant records are private. Never pool test with holdout.
"""
from collections import defaultdict
from hashlib import sha256
import math
import struct

import numpy as np

from data.partitions import HOLDOUT, TEMPORAL
from data.windows import STEP, Series, Settings, Windows, cohort, nearest
from pipeline.native_data import DEVELOPMENT, SOURCES
from trainers.origin_stats import _array, _collect, _text
from trainers.paired_rmse import HORIZONS, ParticipantStats


def _require(ok):
    if not ok:
        raise ValueError("Invalid frozen outer forecast support")


_MARKERS = ("scenario", "scenario_seed", "_chronos_sample", "_chronos_split", "_chronos_support")


class _OuterRows:
    """Dataset adapter retaining dataset identity across Ohio source years."""

    def __init__(self, data, *, partition, settings, expected_cohorts, expected_visits):
        self.data = data
        self.partition = partition
        self.settings = settings
        self.cohorts = frozenset(expected_cohorts)
        self.visits = tuple(expected_visits)
        self._check()

    def _check(self):
        data = self.data
        _require(self.partition in ("test", "holdout") and type(data) is Windows
                 and data.partition == self.partition and not data.augment
                 and type(data.withhold) is list and not data.withhold
                 and type(self.settings) is Settings and self.settings.target_seconds == 120
                 and data.cfg == self.settings)
        allowed = HOLDOUT if self.partition == "holdout" else DEVELOPMENT
        _require(self.cohorts and self.cohorts <= allowed
                 and {s.cohort for s in data.series} == self.cohorts)
        _require(not any(hasattr(item, k) for item in (data, *data.series) for k in _MARKERS))
        sources = {s.record.key: s for s in data.series}
        _require(len(sources) == len(data.series) == len(self.visits)
                 and sources.keys() == set(self.visits))
        _require(np.array_equal(data.ends, np.cumsum([len(s.origins) for s in data.series])))
        for s in data.series:
            r = s.record
            _require(type(s) is Series and s.partition == self.partition and s.cfg == self.settings
                     and r.dataset in SOURCES and s.cohort == cohort(r.dataset)
                     and s.cadence == r.cadence // 5
                     and all(isinstance(k, str) and k.strip() for k in r.key))
            if r.dataset in TEMPORAL:
                _require(r.visit == ("testing" if r.dataset.startswith("Ohio") else "test"))
            _require(s.times.dtype == s.origins.dtype == np.int64 and s.origins.ndim == 1
                     and len(s.origins) and s.times.ndim == 1 and s.times.shape == s.values.shape
                     and np.isfinite(s.values).all() and (s.values > 0).all()
                     and (s.times[1:] > s.times[:-1]).all()
                     and np.array_equal(s.origins, s._origins()))
        return sources

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        s = self.data.series[self.data.ends.searchsorted(index, side="right")]
        return dict(row, dataset=s.record.dataset)


def _checked_batches(sources, batches):
    # At 120 s adjacent five-minute target intervals cannot overlap. nearest
    # includes endpoints and chooses the earlier measurement on an exact tie.
    for batch, pred in batches:
        origins = _array(batch["origin"])
        _require(origins.ndim == 1 and origins.dtype == np.int64 and len(origins))
        n = len(origins)
        fields = ("dataset", "person", "visit", "cohort")
        _require(all(k in batch and not isinstance(batch[k], str) and len(batch[k]) == n
                     for k in fields))
        indices = defaultdict(list)
        for i, key in enumerate(zip(*(batch[k] for k in fields))):
            _require(key[:3] in sources and sources[key[:3]].cohort == key[3])
            indices[key[:3]].append(i)

        truth = np.full((n, 24), np.nan, dtype=np.float32)
        offsets = np.full((n, 24), np.nan)
        for key, rows in indices.items():
            s = sources[key]
            times = origins[rows]
            pos = s.origins.searchsorted(times)
            _require((pos < len(s.origins)).all() and np.array_equal(s.origins[pos], times))
            desired = times[:, None] + STEP * np.arange(1, 25)
            ix = nearest(s.times, desired, s.cfg.target_seconds * 1e9)
            valid = ix >= 0
            truth[rows] = np.where(valid, s.values[ix], np.nan)
            offsets[rows] = np.where(valid, (s.times[ix] - desired) / 1e9, np.nan)

        # Windows emits float32. Verify every column, including absent targets,
        # then collect only reconstructed values with full precision offsets.
        for field, expected in (("future", truth), ("offsets", offsets.astype("f"))):
            actual = _array(batch[field])
            _require(actual.dtype.kind == "f" and np.array_equal(actual, expected, equal_nan=True))
        yield dict(batch, future=truth, offsets=offsets), pred


def _participant_stats(rows, batches):
    """Require exactly one prediction per eligible origin, in any batch order."""
    _require(type(rows) is _OuterRows)
    sources = rows._check()
    groups = _collect(rows.data, _checked_batches(sources, batches))
    pooled = defaultdict(list)
    for (name, person, visit), visits in groups.items():
        for dataset, (origins, seen, values) in visits.items():
            _require(seen.all())
            pooled[name, person].append((dataset, visit, origins, values))

    result = []
    for (name, person), visits in sorted(pooled.items()):
        visits.sort(key=lambda v: v[:2])
        for col, minutes in enumerate(HORIZONS):
            digest = sha256(b"native-outer-v1\0")
            for field in (rows.partition, name, person):
                _text(digest, field)
            digest.update(struct.pack(">I", minutes))
            sums, count = [], 0
            for dataset, visit, origins, values in visits:
                y, offsets, errors = values[:, :, col].T
                keep = np.isfinite(y)
                n = int(keep.sum())
                if not n:
                    continue
                _text(digest, dataset)
                _text(digest, visit)
                digest.update(struct.pack(">Q", n))
                # Bind exact native timestamps and unrounded source values even
                # when different measurements reduce to the same float32 label.
                s = sources[dataset, person, visit]
                delta = np.rint(offsets[keep] * 1e9).astype("i8")
                measured = origins[keep] + (minutes // 5) * STEP + delta
                ix = s.times.searchsorted(measured)
                _require((ix < len(s.times)).all() and np.array_equal(s.times[ix], measured))
                records = np.empty(n, dtype=[("origin", ">i8"), ("measured", ">i8"), ("y", ">f8")])
                records["origin"], records["measured"], records["y"] = origins[keep], measured, s.values[ix]
                digest.update(records.tobytes())
                sums.append(math.fsum(errors[keep]))
                count += n
            if count:
                result.append(ParticipantStats(name, person, minutes, math.fsum(sums),
                                               count, digest.hexdigest()))
    _require(result)
    return result
