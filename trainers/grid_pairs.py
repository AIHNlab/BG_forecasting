"""Private measured pairs for descriptive CG-EGA. No grid classification.

Caller independently verifies and freezes the visit inventory, split, scaler,
ordered full-population predictions and row identity. A matrix alone cannot
detect a missing whole visit or a row permutation. Never log private batches.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from data.partitions import HOLDOUT, TEMPORAL
from data.recordings import Recording
from data.windows import HORIZONS, STEP, Series, Settings, Windows, cohort, nearest
from pipeline.native_data import SOURCES
from pipeline.native_pack import _validate
from pipeline.outer_manifest import _FIELDS


_TOL = 120_000_000_000


@dataclass(frozen=True, repr=False)
class GridPairs:
    visit_key: tuple
    cohort: str
    cadence_minutes: int
    horizon_minutes: int
    actual: np.ndarray
    forecast: np.ndarray
    origins: int
    measured_points: int
    no_predecessor: int
    origin_gap: int
    reference_gap: int

    @property
    def pairs(self):
        return len(self.actual)


def _require(ok):
    if not ok:
        raise ValueError("Invalid native grid pair inputs")


def _check(data, predictions, chunk):
    _require(type(chunk) is int and chunk > 0 and type(data) is Windows
             and data.partition in ("validation", "test", "holdout") and data.series
             and not data.augment and not data.withhold and type(data.cfg) is Settings
             and data.cfg.stride == 1 and data.cfg.target_seconds == data.cfg.jitter_seconds == 120
             and vars(data).keys() == {"series", "partition", "cfg", "ends", "stats",
                                        "augment", "epoch", "withhold"})
    seen, intervals = set(), defaultdict(list)
    for s in data.series:
        _require(type(s) is Series and vars(s).keys() == _FIELDS and type(s.record) is Recording
                 and s.partition == data.partition and s.cfg == data.cfg)
        r = s.record
        _require(all(type(k) is str and k.strip() for k in r.key) and r.key not in seen
                 and r.dataset in SOURCES and s.cohort == cohort(r.dataset)
                 and (data.partition == "holdout") == (r.dataset in HOLDOUT)
                 and type(s.cadence) is int and s.cadence == r.cadence // 5)
        if r.dataset in TEMPORAL:
            if data.partition == "test":
                _require(r.visit == ("testing" if s.cohort == "Ohio" else "test"))
            else:
                _require(r.visit not in ("testing", "test"))
        seen.add(r.key)
        _validate(s)
        lo, hi = int(s.times[0]), int(s.times[-1])
        limit = np.iinfo(np.int64).max - 25*STEP
        _require(-limit < lo <= hi < limit and hi-lo < limit and len(s.origins)
                 and np.array_equal(s.origins, Series._origins(s)))
        # Outer visits also obey the independently checked source manifest.
        # In validation a sparse tail or a delayed event is not a CGM gap
        # between two earlier consecutive readings.
        if data.partition != "validation":
            _require(abs(np.median(np.diff(s.times)) - s.cadence*STEP) <= _TOL)
            for times, available, _ in s.events.values():
                if len(times):
                    lo, hi = min(lo, int(times[0])), max(hi, int(available.max()))
            for gaps in s.gaps.values():
                if len(gaps):
                    lo, hi = min(lo, int(gaps[0])), max(hi, int(gaps[-1]))
        intervals[s.cohort, r.person].append((lo, hi))
    for visits in intervals.values():
        visits.sort()
        _require(all(a[1] < b[0] for a, b in zip(visits, visits[1:])))
    _require(np.array_equal(data.ends, np.cumsum([len(s.origins) for s in data.series])))
    _require(type(predictions) is np.ndarray and predictions.dtype.kind in "fiu"
             and predictions.shape in ((len(data), 24), (len(data), 3)))
    columns = (5, 11, 23) if predictions.shape[1] == 24 else (0, 1, 2)
    _require(all(np.isfinite(predictions[:, col]).all() for col in columns))
    return columns


def iter_grid_pairs(data, predictions, *, chunk=8192):
    """Yield visit, then 30/60/120 minutes, then chronological origin chunks.

    Supply mg/dL columns 5,11,23 (zero-based) of a 24-slot array or the same
    three columns in that order. Each row of actual and forecast is [prior,
    current]. Each measured point is counted once as a potential current point.
    measured_points = pairs + no_predecessor + origin_gap + reference_gap.
    Exclusions take that priority. no_predecessor includes a missing prior
    target. origins - measured_points counts missing current targets. A chunk
    may contain zero pairs. Never join chunks from different visits.
    """
    columns = _check(data, predictions, chunk)
    base = 0
    for s in data.series:
        cadence = s.cadence * STEP
        for h, col in zip(HORIZONS, columns):
            for start in range(0, len(s.origins), chunk):
                stop = min(start + chunk, len(s.origins))
                # Include one preceding row only as context for this block.
                left = max(0, start - 1)
                t = s.origins[left:stop]
                i = s.times.searchsorted(t)
                j = nearest(s.times, t + h*STEP, _TOL)
                measured = int(np.count_nonzero(j[start-left:] >= 0))
                both = (j[:-1] >= 0) & (j[1:] >= 0)
                adjacent = both & (np.diff(i) == 1) & (abs(np.diff(t) - cadence) <= _TOL)
                gaps = np.diff(s.times[np.maximum(j, 0)])
                keep = adjacent & (np.diff(j) == 1) & (abs(gaps - cadence) <= _TOL)
                ix = np.flatnonzero(keep)[:, None] + np.arange(2)
                actual = s.values[j[ix]]
                forecast = predictions[base + left + ix, col]
                actual.flags.writeable = forecast.flags.writeable = False
                yield GridPairs(s.record.key, s.cohort, s.record.cadence, h*5, actual, forecast,
                                stop-start, measured, measured-int(both.sum()),
                                int((both & ~adjacent).sum()), int((adjacent & ~keep).sum()))
        base += len(s.origins)
