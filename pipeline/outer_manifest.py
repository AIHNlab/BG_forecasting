"""Private, in-memory verification of unfiltered native_data.prepare(evaluation=True) blocks.

Independently retain the development split, approved outer content SHA256 and
frozen training scaler SHA256 separately from the blocks being checked.
Never publish these pins or use the observed manifest as its own approval.
Raw source intervals, identity crosswalks and file membership require separate
audit before cleaning. This module reads no files and performs no fitting.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.partitions import HOLDOUT, TEMPORAL
from data.recordings import Recording
from data.windows import CHANNELS, HORIZONS, STEP, Series, Settings, TrainingStats, Windows, cohort, nearest
from pipeline.native_data import DEVELOPMENT, SOURCES
from pipeline.native_pack import _arrays, _validate


_ROLES = ("train", "validation", "test", "holdout")
_FIELDS = {"record", "partition", "cfg", "cohort", "cadence", "tz", "conflicts",
           "times", "values", "events", "gaps", "starts", "start", "origins"}


@dataclass(frozen=True, repr=False)
class OuterManifest:
    split: str
    content_sha256: str
    coverage: dict


def _require(ok, field):
    if not ok:
        raise ValueError("Outer verification failed: " + field)


def _pin(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "SHA256")


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _add(h, value):
    payload = _json(value)
    h.update(len(payload).to_bytes(8, "big"))
    h.update(payload)


def _check_series(s, role):
    _require(type(s) is Series and vars(s).keys() == _FIELDS and s.partition == role,
             "partition, marker or series schema")
    r = s.record
    _require(type(r) is Recording and all(type(x) is str and x.strip() for x in r.key)
             and r.dataset in SOURCES and s.cohort == cohort(r.dataset)
             and (role == "holdout") == (r.dataset in HOLDOUT), "source or transfer role")
    _require(type(s.cfg) is Settings and _json(asdict(s.cfg)) == _json(asdict(Settings()))
             and type(s.cadence) is int and s.cadence == r.cadence // 5, "settings or cadence")
    _require(type(r.clinical) is Clinical and r.clinical.source == r.dataset, "clinical source")
    r.clinical.treatment()
    _require(type(s.events) is dict and type(s.gaps) is dict and
             set(s.events) | set(s.gaps) <= set(CHANNELS[1:]) and
             all(type(e) is tuple and len(e) == 3 for e in s.events.values()), "event channels")
    _require(all(type(a) is np.ndarray and
                 (a.dtype != np.int64 or not np.any(a == np.iinfo(np.int64).min))
                 for _, a in _arrays(s)), "array type or missing timestamp")
    _validate(s)
    _require(isinstance(s.conflicts, (int, np.integer)) and s.conflicts >= 0, "conflicts")
    _require(np.array_equal(s.origins, Series._origins(s)), "origin eligibility")
    if len(s.origins):
        # Check typical observed interval, allowing outages and native jitter.
        _require(abs(np.median(np.diff(s.times)) - s.cadence * STEP) <= 120 * 10**9,
                 "observed cadence")
    early = []
    for times, available, _ in s.events.values():
        n = times.searchsorted(s.times[0])
        early.extend(zip(available[:n], times[:n]))
    early.sort()
    _require(np.array_equal(s.starts, np.array([a for a, _ in early], dtype=np.int64))
             and np.array_equal(s.start, np.minimum.accumulate([s.times[0]] + [t for _, t in early])),
             "causal padding")


def _bind(h, s):
    clinical = asdict(s.record.clinical)
    stamp = clinical["available_at"]
    if stamp is not None:
        _require(isinstance(stamp, pd.Timestamp) and not pd.isna(stamp), "clinical availability")
        clinical["available_at"] = [stamp.value, str(stamp.tz)]
    counts = {}
    for step in HORIZONS:
        target = nearest(s.times, s.origins + step * STEP, s.cfg.target_seconds * 1e9)
        counts[f"targets_{step * 5}"] = int(np.count_nonzero(target >= 0))
    counts.update(visits=1, zero_origins=int(not len(s.origins)), origins=len(s.origins),
                  measured=len(s.times), conflicts=int(s.conflicts))
    _add(h, [s.partition, s.record.key, s.cohort, s.cadence, str(s.tz), clinical, counts])
    for name, values in _arrays(s):
        dtype = values.dtype.newbyteorder("<")
        _add(h, [name, dtype.str, len(values)])
        h.update(np.ascontiguousarray(values, dtype=dtype).view(np.uint8))
    return counts


def _boundaries(rows, audited_tails):
    # Reconstruct the exact prepare() split payload using every original key.
    # Never rerun assign(), which consults external T1DEXI directories.
    roles, bounds = {}, {}
    periods = defaultdict(set)
    people = defaultdict(list)
    accepted = Counter()
    for s in rows:
        r, part = s.record, s.partition
        key = r.key
        _require((key, part) not in bounds, "duplicate visit")
        lo, hi = int(s.times[0]), int(s.times[-1])
        bounds[key, part] = lo, hi
        role = part
        if r.dataset in TEMPORAL:
            pair = ("training", "testing") if s.cohort == "Ohio" else ("train", "test")
            _require(r.visit == pair[int(part == "test")], "official period")
            periods[r.participant_key].add(part)
            if part != "test":
                role = "temporal"
        _require(roles.setdefault(key, role) == role, "visit crosses partitions")
        # Keep CGM bounds above for the historical split. For the independent
        # check include retained event starts, delayed availability and gaps.
        for times, available, _ in s.events.values():
            if len(times):
                lo, hi = min(lo, int(times[0])), max(hi, int(available.max()))
        for times in s.gaps.values():
            if len(times):
                lo, hi = min(lo, int(times[0])), max(hi, int(times[-1]))
        people[s.cohort, r.person].append((lo, hi, part, r.dataset in TEMPORAL, s))
    _require(all(parts == set(_ROLES[:3]) for parts in periods.values()), "incomplete periods")
    for history in people.values():
        # Includes distinct Ohio years in a single participant namespace.
        history.sort(key=lambda r: r[:4])
        for a, b in zip(history, history[1:]):
            if a[1] >= b[0]:
                # An extended bolus can start in validation and finish only
                # after the next file begins. It cannot be used by ANY
                # validation origin. Count and bind it, never move it.
                s, nxt = a[4], b[4]
                d = s.record.dataset
                _require(d in audited_tails and d == nxt.record.dataset and a[3]
                         and (a[2], b[2]) == ("validation", "test")
                         and s.times[-1] < b[0], "overlapping cleaned intervals")
                _require(all(not len(g) or g[-1] < b[0] for g in s.gaps.values()),
                         "overlapping gap markers")
                n = 0
                for name, (times, available, _) in s.events.items():
                    crossed = available >= b[0]
                    if crossed.any():
                        _require(name == "bolus" and (times[crossed] <= s.times[-1]).all()
                                 and (available[crossed] > s.times[-1]).all(),
                                 "overlapping usable records")
                        n += int(crossed.sum())
                _require(n == 1, "unaudited overlapping delivery count")
                accepted[d] += n
            if a[3]:
                _require(_ROLES.index(a[2]) <= _ROLES.index(b[2]), "temporal order")
            else:
                _require(a[2] == b[2], "participant crosses partitions")
    _require(dict(accepted) == audited_tails, "audited delivery count")
    payload = [(k, roles[k], bounds.get((k, "train")), bounds.get((k, "validation")))
               for k in sorted(roles)]
    return sha256(json.dumps(payload).encode()).hexdigest()


def outer_manifest(blocks, *, split, audited_tails=None):
    """Compute private content pin and source-level counts before any Windows filtering."""
    _pin(split)
    # No exceptions by default. The caller must independently establish
    # exact, per-source counts of unusable delayed validation boluses.
    if audited_tails is None:
        audited_tails = {}
    _require(type(audited_tails) is dict and set(audited_tails) <= TEMPORAL and
             all(type(n) is int and n > 0 for n in audited_tails.values()), "audited delivery counts")
    _require(type(blocks) is dict and blocks.keys() == set(_ROLES), "all four partitions")
    h = sha256(b"outer-native-v1\0")
    _add(h, [split, asdict(Settings()), HORIZONS, audited_tails])
    coverage, rows = {}, []
    for role in _ROLES:
        group = blocks[role]
        _require(type(group) is list and group, "unfiltered list")
        for s in group:
            _check_series(s, role)
        expected = HOLDOUT if role == "holdout" else set(SOURCES) - HOLDOUT
        _require({s.record.dataset for s in group} == expected, "source coverage")
        support = defaultdict(Counter)
        counts = defaultdict(Counter)
        participants = defaultdict(lambda: defaultdict(set))
        for s in sorted(group, key=lambda item: item.record.key):
            row = _bind(h, s)
            counts[s.record.dataset].update(row)
            support[s.cohort].update(row)
            group_people = participants[s.record.dataset]
            for name in ("visits", "origins", *(f"targets_{step * 5}" for step in HORIZONS)):
                if row[name] > 0:
                    group_people[name].add(s.record.person)
            rows.append(s)
        _require(set(support) == (HOLDOUT if role == "holdout" else DEVELOPMENT)
                 and all(c[f"targets_{step * 5}"] for c in support.values() for step in HORIZONS),
                 "measured cohort horizons")
        for name, c in counts.items():
            for key in ("visits", "origins", *(f"targets_{step * 5}" for step in HORIZONS)):
                c["people_" + key] = len(participants[name][key])
        coverage[role] = {name: dict(c) for name, c in counts.items()}
    _require(_boundaries(rows, audited_tails) == split, "source split")
    _add(h, coverage)
    return OuterManifest(split, h.hexdigest(), coverage)


def verify_outer(blocks, *, role, split, expected_split, expected_content_sha256,
                 frozen, scaler_sha256, audited_tails=None):
    """Return only the requested deterministic Windows, sharing verified source arrays.

    Supply frozen=TrainingStats.state() from the independently verified fit and
    the same scaler_sha256 convention as trainers.verified_validation. Keep the
    blocks immutable from verification through inference. Reverify after reload.
    """
    _require(role in ("test", "holdout"), "evaluation role")
    for pin in (expected_split, expected_content_sha256, scaler_sha256):
        _pin(pin)
    _require(split == expected_split, "approved split")
    _require(type(frozen) is dict and frozen.keys() == {"mean", "scale", "count", "tokens"},
             "scaler fields")
    stats = TrainingStats.from_state(frozen)
    state = stats.state()
    _require(_json(state) == _json(frozen) and (stats.count >= 0).all()
             and all(type(t) is str for t in stats.support)
             and stats.support == sorted(set(stats.support))
             and sha256(json.dumps(state, sort_keys=True).encode()).hexdigest() == scaler_sha256,
             "frozen scaler")
    manifest = outer_manifest(blocks, split=split, audited_tails=audited_tails)
    _require(manifest.content_sha256 == expected_content_sha256, "approved content")
    return Windows(sorted(blocks[role], key=lambda s: s.record.key), stats)
