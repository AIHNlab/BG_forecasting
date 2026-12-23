"""Private CPU statistics from frozen native validation forecasts.

Feed (batch, prediction_mg_dl) pairs using the same physical units as Metrics.add.
For neural outputs apply pred * data.stats.scale[0] + data.stats.mean[0] first.
Use DataLoader(ValidationRows(data), ...) to retain source years across visits.
Compare models in the same identity and time namespace. Packed and original
windows intentionally do not share fingerprints. Keep the returned rows private.
"""
from collections import defaultdict
from hashlib import sha256
import math
import struct

import numpy as np

from data.partitions import HOLDOUT
from trainers.paired_rmse import HORIZONS, ParticipantStats


def _require(ok):
    if not ok:
        raise ValueError("Invalid or unmatched frozen validation batch")


def _check(data):
    _require(data.partition == "validation" and not data.augment and len(data) > 0)
    _require(all(s.partition == "validation" and s.record.dataset not in HOLDOUT
                 for s in data.series))


class ValidationRows:
    """Indexable adapter. Preserve Windows fields and add the source dataset."""

    def __init__(self, data):
        _check(data)
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        batch = self.data[index]
        series = self.data.series[self.data.ends.searchsorted(index, side="right")]
        return dict(batch, dataset=series.record.dataset)


def _array(value):
    if hasattr(value, "detach"):
        _require(value.device.type == "cpu")
        value = value.detach().numpy()
    return np.asarray(value)


def _text(digest, value):
    raw = value.encode("utf-8")
    digest.update(struct.pack(">Q", len(raw)))
    digest.update(raw)


def _collect(data, batches):
    # Dense storage in original order bounds memory and detects gaps/replays
    # even if both forecasts are missing the same rows.
    groups = defaultdict(dict)
    for series in data.series:
        record = series.record
        key = (series.cohort, record.person, record.visit)
        _require(all(isinstance(x, str) and x.strip() for x in (*key, record.dataset)))
        sources = groups[key]
        _require(record.dataset not in sources)
        origins = series.origins
        _require(np.all(origins[1:] > origins[:-1]))
        sources[record.dataset] = (origins, np.zeros(len(origins), dtype=bool),
                                   np.empty((len(origins), 3, 3), dtype=np.float64))

    columns = [h // 5 - 1 for h in HORIZONS]
    for batch, prediction in batches:
        origins = _array(batch["origin"])
        _require(origins.dtype.kind == "i" and origins.ndim == 1 and len(origins))
        n = len(origins)
        meta = [batch[k] for k in ("cohort", "person", "visit")]
        if "dataset" in batch:
            meta.append(batch["dataset"])
        _require(all(not isinstance(v, str) and len(v) == n for v in meta))
        matrices = [_array(x) for x in (batch["future"], batch["offsets"], prediction)]
        _require(all(x.shape == (n, 24) and x.dtype.kind in "fiu" for x in matrices))
        y, offset, pred = (x[:, columns].astype(np.float64) for x in matrices)
        _require(np.isfinite(pred).all() and not np.isinf(y).any() and not np.isinf(offset).any())
        _require(np.array_equal(np.isnan(y), np.isnan(offset)))
        _require(np.all(np.abs(offset[np.isfinite(offset)]) <= data.cfg.target_seconds))
        with np.errstate(over="ignore"):
            error = np.square(pred - y)
        _require(not np.isinf(error).any())
        for i, fields in enumerate(zip(*meta)):
            sources = groups.get(fields[:3])
            _require(sources and (len(fields) == 4 or len(sources) == 1))
            source = fields[3] if len(fields) == 4 else next(iter(sources))
            _require(source in sources)
            times, seen, values = sources[source]
            j = times.searchsorted(origins[i])
            _require(j < len(times) and times[j] == origins[i] and not seen[j])
            seen[j] = True
            values[j] = (y[i], offset[i], error[i])
    return groups


def participant_stats(data, batches):
    """Pool visits into one ParticipantStats per supported participant-horizon.

    Hash canonical source, visit, signed nanosecond origin, measured offset and
    target in fixed byte order. Forecasts never enter the fingerprint. Each
    expected window must occur exactly once, even with no measured horizon.
    """
    _check(data)
    groups = _collect(data, batches)
    pooled = defaultdict(list)
    for (cohort, person, visit), sources in groups.items():
        for dataset, (origins, seen, values) in sources.items():
            _require(seen.all())
            pooled[cohort, person].append((dataset, visit, origins, values))

    rows = []
    for (cohort, person), visits in sorted(pooled.items()):
        visits.sort(key=lambda row: row[:2])
        for col, minutes in enumerate(HORIZONS):
            digest = sha256(b"native-validation-v1\0")
            _text(digest, cohort)
            _text(digest, person)
            digest.update(struct.pack(">I", minutes))
            sums = []
            count = 0
            for dataset, visit, origins, values in visits:
                y, offsets, errors = values[:, :, col].T
                keep = np.isfinite(y)
                n = int(keep.sum())
                if not n:
                    continue
                _text(digest, dataset)
                _text(digest, visit)
                digest.update(struct.pack(">Q", n))
                records = np.empty(n, dtype=[("origin", ">i8"), ("offset", ">f8"), ("y", ">f8")])
                records["origin"] = origins[keep]
                records["offset"] = offsets[keep] + 0.  # normalize signed zero
                records["y"] = y[keep] + 0.
                digest.update(records.tobytes())
                sums.append(math.fsum(errors[keep]))
                count += n
            if count:
                rows.append(ParticipantStats(cohort, person, minutes, math.fsum(sums),
                                             count, digest.hexdigest()))
    _require(rows)
    return rows
