"""Descriptive recent-CGM coverage in one outer partition. No fitting or scoring.

Pass unfiltered blocks and the same independently approved pins as verify_outer.
Keep coverage_sha256 separately and privately. Only coverage contains aggregate
counts. Each measure reports origins, contributing visits and distinct people.
Warmup, complete, below_75 and incomplete partition all cleaned measurements.
Primary is the original rule (it can include warmup). incomplete_no_primary
counts incomplete origins in visits with no primary origins. targets_* count
measured endpoints among incomplete origins, never a condition for inclusion.

For separate diagnostic replay call verify_recent_coverage with the external
coverage pin. Keep blocks and rows immutable throughout, and call rows.reverify
with the same blocks and independent pins before and after use. Rows and pins
are private. Never substitute these rows for the ordinary outer population.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from data.windows import HORIZONS, STEP, Series, Settings, TrainingStats, Windows, nearest
from pipeline.outer_manifest import _add, _json, _pin, verify_outer


_CHUNK = 65536
# Source indices bind exact timestamps and values through the outer content pin.
_ROWS = np.dtype([("origin", "<i8"), ("slots", "u1"), ("eligible", "u1"),
                  ("targets", "<i8", (len(HORIZONS),))])


@dataclass(frozen=True, repr=False)
class RecentCoverage:
    role: str
    coverage_sha256: str
    coverage: dict


def _readonly(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype)


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _Visit:
    """Expose native row construction without replacing the source origins."""
    source: Series
    origins: np.ndarray
    native_slots: np.ndarray

    @property
    def record(self):
        return self.source.record

    @property
    def cohort(self):
        return self.source.cohort

    @property
    def tz(self):
        return self.source.tz

    def inputs(self, origin, hidden):
        return self.source.inputs(origin, hidden)

    def targets(self, origin):
        return self.source.targets(origin)


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class RecentRows:
    """Separate indexable dataset, including origins with no measured endpoints.

    Key rows by (dataset, person, visit, origin). Native future and offsets use
    columns 5, 11 and 23 for 30, 60 and 120 minutes. stats.state() is frozen
    training preprocessing. The dataset can be empty and is never a Windows.
    """
    partition: str
    coverage_sha256: str
    stats: TrainingStats
    series: tuple
    ends: np.ndarray

    cfg = Settings()
    augment = False
    epoch = 0
    withhold = ()

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError(index)
        index = int(index)
        i = self.ends.searchsorted(index, side="right")
        visit = self.series[i]
        local = index - (int(self.ends[i-1]) if i else 0)
        # Reuse the exact native padding, masking, interpolation, scaling,
        # metadata and label code. No ordinary Windows wraps the new origins.
        row = Windows.__getitem__(self, index)
        return dict(row, dataset=visit.record.dataset, cadence_minutes=visit.record.cadence,
                    native_slots=int(visit.native_slots[local]))

    def reverify(self, blocks, *, expected_coverage_sha256, **outer):
        """Recheck both the approved sources and this live selection."""
        fresh = verify_recent_coverage(blocks, expected_coverage_sha256=expected_coverage_sha256,
                                       **outer)
        if (type(self) is not RecentRows or self.partition != fresh.partition
                or self.coverage_sha256 != fresh.coverage_sha256
                or type(self.stats) is not TrainingStats
                or vars(self.stats).keys() != vars(fresh.stats).keys()
                or _json(self.stats.state()) != _json(fresh.stats.state())
                or not np.array_equal(self.ends, fresh.ends) or len(self.series) != len(fresh.series)
                or any(type(a) is not _Visit or a.source is not b.source
                       or not np.array_equal(a.origins, b.origins)
                       or not np.array_equal(a.native_slots, b.native_slots)
                       for a, b in zip(self.series, fresh.series))):
            raise ValueError("Changed recent coverage rows")


def _slots(s, origins):
    # Current is measured. With 120 s tolerance, adjacent native slots are
    # disjoint and every nonzero lag must match strictly before its origin.
    slots = np.ones(len(origins), dtype=np.uint8)
    for lag in range(s.cadence, 24, s.cadence):
        ix = nearest(s.times, origins - lag * STEP, s.cfg.jitter_seconds * 1e9)
        slots += (ix >= 0) & (s.times[ix] > origins - 24 * STEP)
    return slots


def _visit(s, digest, retain):
    first, last = int(s.times[0]), int(s.times[-1])
    limit = np.iinfo(np.int64)
    if (first < limit.min + s.cfg.steps * STEP or last > limit.max - 24 * STEP
            or last - first > limit.max - s.cfg.steps * STEP):
        raise ValueError("Recent coverage outside timestamp range")
    _add(digest, [s.record.key, s.cohort, s.record.cadence, len(s.times)])
    counts = Counter(measured=len(s.times), primary=len(s.origins))
    origins, observed = [], []
    total = 24 // s.cadence
    for start in range(0, len(s.times), _CHUNK):
        t = s.times[start:start+_CHUNK]
        slots = _slots(s, t)
        warmup = t - first < 24 * STEP
        full = slots == total
        # Even within warmup, full native coverage must recover exactly the
        # primary rule. Fail closed if the two eligibility definitions drift.
        lo, hi = s.origins.searchsorted([t[0], t[-1] + 1])
        if not np.array_equal(t[full], s.origins[lo:hi]):
            raise ValueError("Recent slot counts disagree with primary eligibility")
        low = slots * 4 < total * 3
        eligible = ~warmup & ~full & ~low
        counts.update(warmup=np.count_nonzero(warmup),
                      complete=np.count_nonzero(~warmup & full),
                      below_75=np.count_nonzero(~warmup & low),
                      incomplete=np.count_nonzero(eligible))
        if retain and eligible.any():
            origins.append(t[eligible])
            observed.append(slots[eligible])

        records = np.empty(len(t), dtype=_ROWS)
        records["origin"], records["slots"], records["eligible"] = t, slots, eligible
        # Canonical target intervals do not overlap. As in Series.targets,
        # nearest includes the tolerance endpoints and breaks ties earlier.
        for j, step in enumerate(HORIZONS):
            ix = nearest(s.times, t + step * STEP, s.cfg.target_seconds * 1e9)
            records["targets"][:, j] = ix
            counts[f"targets_{step * 5}"] += np.count_nonzero(eligible & (ix >= 0))
        digest.update(records.view(np.uint8))

    # The ordinary check skips observed cadence on zero-primary visits.
    counts["incomplete_no_primary"] = 0 if len(s.origins) else counts["incomplete"]
    if (counts["incomplete_no_primary"]
            and abs(np.median(np.diff(s.times)) - s.cadence * STEP) > 120 * 10**9):
        raise ValueError("Invalid observed cadence for recent coverage")
    if not origins:
        return counts, None
    return counts, _Visit(s, _readonly(np.concatenate(origins)), _readonly(np.concatenate(observed)))


def _scan(blocks, outer, retain):
    stats = verify_outer(blocks, **outer).stats
    role = outer["role"]
    digest = sha256(b"recent-native-v1\0")
    _add(digest, [role, outer["expected_split"], outer["expected_content_sha256"],
                  outer["scaler_sha256"], HORIZONS])
    selected, coverage, people = [], {}, defaultdict(set)
    # verify_outer authenticates all four blocks, then filters zero-primary
    # visits in its return value. Scan the original authenticated list instead.
    for s in sorted(blocks[role], key=lambda item: item.record.key):
        counts, visit = _visit(s, digest, retain)
        if visit is not None:
            selected.append(visit)
        group = coverage.setdefault(s.cohort, {"cadence_minutes": s.record.cadence})
        if group["cadence_minutes"] != s.record.cadence:
            raise ValueError("Mixed cohort cadence")
        for measure, n in counts.items():
            totals = group.setdefault(measure, dict(origins=0, visits=0, people=0))
            if n:
                totals["origins"] += int(n)
                totals["visits"] += 1
                contributors = people[s.cohort, measure]
                contributors.add(s.record.person)
                totals["people"] = len(contributors)
    _add(digest, coverage)
    return RecentCoverage(role, digest.hexdigest(), coverage), stats, tuple(selected)


def recent_coverage(blocks, **outer):
    """Count measured native slots in (t-120 min, t], including current.

    Require 120 elapsed minutes in this visit and partition. Incomplete means
    18–23 of 24 five-minute slots or 6–7 of 8 fifteen-minute slots. Interpolated
    readings do not count. Supply role and every pin required by verify_outer.
    """
    return _scan(blocks, outer, False)[0]


def verify_recent_coverage(blocks, *, expected_coverage_sha256, **outer):
    """Recompute and verify the diagnostic pin before exposing private rows."""
    _pin(expected_coverage_sha256)
    report, stats, visits = _scan(blocks, outer, True)
    if report.coverage_sha256 != expected_coverage_sha256:
        raise ValueError("Unapproved recent coverage")
    ends = np.cumsum([len(visit.origins) for visit in visits], dtype=np.int64)
    return RecentRows(report.role, report.coverage_sha256, stats, visits, _readonly(ends))
