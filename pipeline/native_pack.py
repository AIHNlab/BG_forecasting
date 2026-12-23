"""Private development NPZ. Pseudonymized measurements remain sensitive.

The expected digest binds the declared source split, not archive integrity.
Use a separately verified file hash for transport.
"""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from data.clinical import Clinical
from data.partitions import HOLDOUT, TEMPORAL
from data.recordings import Recording
from data.windows import CHANNELS, Series, Settings, cohort
from pipeline.native_data import SOURCES

ROLES = ("train", "validation")
DATASETS = set(SOURCES) - HOLDOUT
FIELDS = ("diagnosis", "insulin", "delivery", "automated", "sex", "age", "bmi")
BASE = ("times", "values", "origins", "starts", "start")
LIMIT = 100 * 366 * 86400 * 10**9


def _require(ok):
    if not ok:
        raise ValueError("Invalid development pack")


def _clinical(dataset, fields):
    _require(set(fields) == set(FIELDS))
    c = Clinical(dataset, **fields)
    _require(c.diagnosis in ("type1", "type2", "no_known_diabetes", "unknown_diagnosis_type"))
    _require(c.sex in ("male", "female", "other", "unknown_biological_sex"))
    for flag in (c.insulin, c.automated):
        _require(flag is None or type(flag) is bool)
    for x in (c.age, c.bmi):
        _require(type(x) in (float, int) and math.isfinite(x) and (x == -1 or 0 < x <= 150))
    c.treatment()
    return c


def _header(digest):
    _require(isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest))
    return dict(version=1, digest=digest, settings=asdict(Settings()))


def _arrays(s):
    for name in BASE:
        yield name, getattr(s, name)
    for ch in CHANNELS[1:]:
        if ch in s.events:
            t, a, v = s.events[ch]
            yield ch, t
            yield ch + "_available", a
            yield ch + "_values", v
        if ch in s.gaps:
            yield ch + "_gap", s.gaps[ch]


def _validate(s):
    for name, arr in _arrays(s):
        _require(arr.ndim == 1)
        if name.endswith("values"):
            _require(arr.dtype == np.float64 and np.isfinite(arr).all() and (arr > 0).all())
        else:
            _require(arr.dtype == np.int64)
            if name != "start" and not name.endswith("_available"):
                _require((arr[1:] >= arr[:-1]).all())
    _require(len(s.times) == len(s.values) > 0 and (s.times[1:] > s.times[:-1]).all())
    _require(len(s.start) == len(s.starts) + 1 and s.start[0] == s.times[0])
    _require((s.start[1:] <= s.start[:-1]).all())
    ix = s.times.searchsorted(s.origins)
    _require((ix < len(s.times)).all() and np.array_equal(s.times[ix], s.origins))
    for ts, avail, values in s.events.values():
        _require(len(ts) == len(avail) == len(values) and (avail >= ts).all())


def _put(z, key, arr):
    # One NPY member at a time, avoiding a second in-memory copy of the cohort.
    with z.open(key + ".npy", "w", force_zip64=True) as stream:
        np.save(stream, arr, allow_pickle=False)


def write_pack(blocks, digest, path):
    """Write a new private file from trusted prepare(evaluation=False) blocks."""
    _require(set(blocks) == set(ROLES) and all(blocks.values()))
    header = _header(digest)
    rows, people, visits, ends = [], {}, {}, {}
    # Ohio source years share one cohort. Use one clock per cohort/person
    # even across source years, visits, and temporal partitions.
    offsets, seen = {}, set()
    for role in ROLES:
        for s in blocks[role]:
            r = s.record
            d = r.dataset
            _require(d in DATASETS and s.partition == role and s.cfg == Settings())
            _require(s.cohort == cohort(d) and s.cadence == r.cadence // 5)
            _require(r.clinical.available_at is None)
            _require((set(s.events) | set(s.gaps)) <= set(CHANNELS[1:]))
            if d in TEMPORAL:
                _require(r.visit not in ("test", "testing"))
            _validate(s)
            if role == "train":
                ends[r.participant_key] = max(ends.get(r.participant_key, s.times[-1]), s.times[-1])
            elif r.participant_key in ends:
                _require(d in TEMPORAL and ends[r.participant_key] < s.times[0])
            key = (s.cohort, r.person)
            offsets[key] = min(offsets.get(key, s.times[0]), s.times[0])
            _require((role, r.key) not in seen)
            seen.add((role, r.key))
            persons = people.setdefault(s.cohort, {})
            person = persons.setdefault(r.person, len(persons))
            names = visits.setdefault((d, person), {})
            visit = names.setdefault(r.visit, len(names))
            fields = {k: getattr(r.clinical, k) for k in FIELDS}
            _clinical(d, fields)
            rows.append([role, d, person, visit, fields, sorted(s.events), sorted(s.gaps)])
    header["rows"] = rows
    payload = json.dumps(header, allow_nan=False).encode()
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        try:
            with ZipFile(f, "w", ZIP_DEFLATED, compresslevel=3) as z:
                _put(z, "header", np.frombuffer(payload, dtype=np.uint8))
                for i, s in enumerate(s for role in ROLES for s in blocks[role]):
                    for key, arr in _arrays(s):
                        if not key.endswith("values"):
                            arr = arr - offsets[s.cohort, s.record.person]
                            _require(((arr > -LIMIT) & (arr < LIMIT)).all())
                        _put(z, f"{i}_{key}", arr)
        except BaseException:
            Path(path).unlink(missing_ok=True)
            raise


def read_pack(path, expected_digest):
    """Return ordered train/validation blocks for pipeline.native_data.datasets."""
    expected = _header(expected_digest)
    blocks = {role: [] for role in ROLES}
    ends, people, visits, seen = {}, {}, {}, set()
    earliest = {}
    with ZipFile(path) as z:
        pending = set(z.namelist())
        _require(len(pending) == len(z.infolist()))

        def get(key):
            name = key + ".npy"
            _require(name in pending)
            pending.remove(name)
            with z.open(name) as stream:
                arr = np.load(stream, allow_pickle=False)
                _require(isinstance(arr, np.ndarray) and arr.ndim == 1 and not stream.read(1))
                return arr

        raw = get("header")
        _require(raw.dtype == np.uint8)
        header = json.loads(raw.tobytes())
        rows = header.pop("rows", None)
        _require(header == expected and isinstance(rows, list))
        for i, (role, d, person, visit, fields, events, gaps) in enumerate(rows):
            _require(role in ROLES and d in DATASETS and not (role == "train" and blocks["validation"]))
            for idx, ids in ((person, people.setdefault(cohort(d), set())),
                             (visit, visits.setdefault((d, person), set()))):
                _require(type(idx) is int and 0 <= idx <= len(ids))
                ids.add(idx)
            for names in (events, gaps):
                _require(names == sorted(set(names)) and set(names) <= set(CHANNELS[1:]))
            r = Recording(d, f"p{person}", f"v{visit}", Path(), _clinical(d, fields))
            _require((role, r.key) not in seen)
            seen.add((role, r.key))

            def array(key):
                a = get(f"{i}_{key}")
                if not key.endswith("values"):
                    _require(a.dtype == np.int64 and ((a > -LIMIT) & (a < LIMIT)).all())
                return a

            s = Series.__new__(Series)
            s.record, s.partition, s.cfg = r, role, Settings()
            s.tz, s.cohort, s.cadence, s.conflicts = None, cohort(d), r.cadence // 5, 0
            for key in BASE:
                setattr(s, key, array(key))
            s.events = {ch: (array(ch), array(ch + "_available"), array(ch + "_values"))
                        for ch in events}
            s.gaps = {ch: array(ch + "_gap") for ch in gaps}
            _validate(s)
            key = (s.cohort, person)
            earliest[key] = min(earliest.get(key, s.times[0]), s.times[0])
            if role == "validation" and r.participant_key in ends:
                _require(d in TEMPORAL and ends[r.participant_key] < s.times[0])
            if role == "train":
                ends[r.participant_key] = max(ends.get(r.participant_key, 0), s.times[-1])
            blocks[role].append(s)
        _require(not pending and all(blocks.values()) and all(t == 0 for t in earliest.values()))
    return blocks
