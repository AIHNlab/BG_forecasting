"""Verify the measured support of the outer nine-contrast forecast family.

Before inference, run outer_support_pin once per authenticated _OuterRows and
retain the two SHA256 values independently. Never derive the expected pins from
a model's output. These private pins cover measured participant-horizons only.
The outer manifest still owns exclusions and input identity. The caller must
separately authenticate prediction provenance, model labels and error sums.
"""
from collections import defaultdict
from collections.abc import Mapping
from hashlib import sha256
import re
import struct

import numpy as np

from data.partitions import HOLDOUT
from data.windows import STEP, nearest
from pipeline.native_data import DEVELOPMENT
from trainers.forecast_family import COMPARATORS, forecast_family
from trainers.origin_stats import _text
from trainers.outer_forecasts import _OuterRows
from trainers.paired_rmse import HORIZONS, _index


_COHORTS = {"test": DEVELOPMENT, "holdout": HOLDOUT}
_ARMS = ("primary", *COMPARATORS)
_RECORD = np.dtype([("origin", ">i8"), ("measured", ">i8"), ("y", ">f8")])
_CHUNK = 65536


def _require(ok):
    if not ok:
        raise ValueError("Invalid or mismatched outer forecast support")


def _pin(partition, support):
    expected = {(name, h) for name in _COHORTS[partition] for h in HORIZONS}
    _require({(name, h) for name, _, h in support} == expected)
    digest = sha256(b"outer-family-support-v1\0")
    _text(digest, partition)
    for (name, person, minutes), (count, fingerprint) in sorted(support.items()):
        _require(0 < count < 2**64 and re.fullmatch("[0-9a-f]{64}", fingerprint))
        _text(digest, name)
        _text(digest, person)
        digest.update(struct.pack(">IQ", minutes, count))
        digest.update(bytes.fromhex(fingerprint))
    return digest.hexdigest()


def _visit(digest, s, minutes):
    # Same measured rows and exact big-endian record layout as
    # outer_forecasts._participant_stats. At 120 s the target bands are
    # disjoint. Match only this horizon, never build [origins,24] or x.
    ix = nearest(s.times, s.origins + (minutes // 5) * STEP, s.cfg.target_seconds * 1e9)
    count = int(np.count_nonzero(ix >= 0))
    if count:
        _text(digest, s.record.dataset)
        _text(digest, s.record.visit)
        digest.update(struct.pack(">Q", count))
        for start in range(0, len(ix), _CHUNK):
            part = ix[start:start + _CHUNK]
            keep = part >= 0
            chosen = part[keep]
            records = np.empty(len(chosen), dtype=_RECORD)
            records["origin"] = s.origins[start:start + _CHUNK][keep]
            records["measured"] = s.times[chosen]
            records["y"] = s.values[chosen]
            digest.update(records.view(np.uint8))
    return count


def outer_support_pin(rows, *, partition):
    """Hash one complete verified role in canonical participant and visit order.

    Pass the full test or holdout adapter before inference. No predictions,
    feature windows, model, participant table or file access are needed.
    """
    _require(type(rows) is _OuterRows and partition in _COHORTS
             and rows.partition == partition and rows.cohorts == _COHORTS[partition])
    sources = rows._check()
    pooled = defaultdict(list)
    for s in sources.values():
        pooled[s.cohort, s.record.person].append(s)
    support = {}
    for (name, person), visits in pooled.items():
        visits.sort(key=lambda s: (s.record.dataset, s.record.visit))
        for minutes in HORIZONS:
            digest = sha256(b"native-outer-v1\0")
            for field in (partition, name, person):
                _text(digest, field)
            digest.update(struct.pack(">I", minutes))
            count = sum(_visit(digest, s, minutes) for s in visits)
            if count:
                support[name, person, minutes] = (count, digest.hexdigest())
    return _pin(partition, support)


def outer_family(*, test, holdout, expected_test_sha256, expected_holdout_sha256,
                 bootstrap_draws=10000, sign_draws=49999, seed=42):
    """Each role maps primary, matched, lstm, global_linear to ParticipantStats iterables.

    Verify every arm against the role's independent pre-inference pin before
    pooling any results. Return the unchanged aggregate forecast_family report.
    """
    verified = {}
    for partition, models, expected in (("test", test, expected_test_sha256),
                                        ("holdout", holdout, expected_holdout_sha256)):
        _require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected)
                 and isinstance(models, Mapping) and set(models) == set(_ARMS))
        for arm in _ARMS:
            stats = tuple(models[arm])
            support = {k: v[:2] for k, v in _index(stats).items()}
            _require(_pin(partition, support) == expected)
            verified[partition, arm] = stats
    combined = {arm: verified["test", arm] + verified["holdout", arm] for arm in _ARMS}
    return forecast_family(**combined, bootstrap_draws=bootstrap_draws,
                           sign_draws=sign_draws, seed=seed)
