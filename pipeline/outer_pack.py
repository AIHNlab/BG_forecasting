"""Private, evaluation-only transport of unfiltered prepare(evaluation=True) blocks.

Contains source identifiers, absolute times and measurements. Keep it outside
the repository and training environment. Use a private Linux directory on
both hosts. Keep the split, approved manifest content, audited tails and
transport hash independently. No raw paths, frames, scalers or checkpoints.

Keep the source blocks unchanged during writing. After loading, pass them
unchanged to verify_outer with the independent frozen scaler and pins, one
evaluation partition at a time.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import stat
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import CHANNELS, Series, Settings, cohort
from pipeline.native_pack import BASE, _arrays, _put
from pipeline.outer_manifest import _ROLES, _pin, outer_manifest


def _require(ok):
    if not ok:
        raise ValueError("Invalid private outer pack or pin")


def _verify(blocks, split, content, tails):
    _pin(content)
    manifest = outer_manifest(blocks, split=split, audited_tails=tails)
    _require(manifest.content_sha256 == content)


@contextmanager
def _parent(path):
    # Hold the directory open through publication or read. Never follow links.
    path = Path(path)
    _require(path.name and ".." not in path.parts)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(path.anchor or ".", flags)
        stack.callback(os.close, parent)
        for name in path.parts[int(path.is_absolute()):-1]:
            parent = os.open(name, flags, dir_fd=parent)
            stack.callback(os.close, parent)
        yield parent, path.name


def _digest(stream):
    stream.seek(0)
    h = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def _zone(tz):
    return None if tz is None else str(tz)


def _header(blocks):
    def row(s):
        fields = asdict(s.record.clinical)
        stamp = fields["available_at"]
        if stamp is not None:
            fields["available_at"] = [stamp.value, _zone(stamp.tz)]
        return [s.record.key, _zone(s.tz), int(s.conflicts), fields, sorted(s.events), sorted(s.gaps)]

    rows = {role: [row(s) for s in blocks[role]] for role in _ROLES}
    return json.dumps(rows, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _encode(stream, blocks):
    with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        _put(archive, "outer_v1", np.frombuffer(_header(blocks), dtype=np.uint8))
        for role in _ROLES:
            for i, series in enumerate(blocks[role]):
                for field, values in _arrays(series):
                    _put(archive, f"{role}_{i}_{field}", values)


def write_outer_pack(blocks, path, *, expected_split, expected_content_sha256, audited_tails=None):
    """Verify the complete source blocks, publish once and return the private archive SHA256."""
    _verify(blocks, expected_split, expected_content_sha256, audited_tails)
    with _parent(path) as (parent, name):
        info = os.fstat(parent)
        _require(info.st_uid == os.getuid() and not info.st_mode & 0o077)
        stage = ".outer-" + secrets.token_hex(16)
        fd = os.open(stage, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "w+b") as stream:
                _encode(stream, blocks)
                stream.flush()
                os.fsync(stream.fileno())
                digest = _digest(stream)
            os.link(stage, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.unlink(stage, dir_fd=parent)
    return digest


def _restore(row, role, array):
    key, tz, conflicts, fields, events, gaps = row
    for channels in (events, gaps):
        _require(channels == sorted(set(channels)) and set(channels) <= set(CHANNELS[1:]))
    stamp = fields["available_at"]
    if stamp is not None:
        ns, zone = stamp
        fields["available_at"] = pd.Timestamp(ns, unit="ns", tz=zone)
    # outer_manifest independently checks the fixed settings, cohort and cadence.
    r = Recording(*key, Path(), Clinical(**fields))
    s = Series.__new__(Series)
    s.record, s.partition, s.cfg = r, role, Settings()
    s.tz, s.conflicts = pd.Timestamp(0, tz=tz).tz, conflicts
    s.cohort, s.cadence = cohort(r.dataset), r.cadence // 5
    for name in BASE:
        setattr(s, name, array(name))
    s.events = {c: (array(c), array(c + "_available"), array(c + "_values")) for c in events}
    s.gaps = {c: array(c + "_gap") for c in gaps}
    return s


def _decode(archive):
    # ZipFile provides constant-time lookup even for tens of thousands of
    # arrays. Read one NPY at a time, never extract members to the filesystem.
    pending = set(archive.namelist())
    _require(len(pending) == len(archive.infolist()))

    def get(key):
        name = key + ".npy"
        _require(name in pending)
        pending.remove(name)
        with archive.open(name) as member:
            values = np.lib.format.read_array(member, allow_pickle=False)
            _require(values.ndim == 1 and not member.read(1))
            values.flags.writeable = False
            return values

    header = get("outer_v1")
    _require(header.dtype == np.uint8)
    raw = header.tobytes()
    rows = json.loads(raw)
    _require(type(rows) is dict and rows.keys() == set(_ROLES))
    blocks = {role: [] for role in _ROLES}
    for role in _ROLES:
        _require(type(rows[role]) is list)
        for i, row in enumerate(rows[role]):
            blocks[role].append(_restore(row, role, lambda k: get(f"{role}_{i}_{k}")))
    _require(not pending and _header(blocks) == raw)
    return blocks


def read_outer_pack(path, *, expected_archive_sha256, expected_split, expected_content_sha256,
                    audited_tails=None):
    """Check bytes before parsing and the full outer manifest before returning any blocks."""
    for pin in (expected_archive_sha256, expected_split, expected_content_sha256):
        _pin(pin)
    with _parent(path) as (parent, name):
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
            before = os.fstat(stream.fileno())
            _require(stat.S_ISREG(before.st_mode))
            _require(_digest(stream) == expected_archive_sha256)
            stream.seek(0)
            with ZipFile(stream) as archive:
                blocks = _decode(archive)
            after = os.fstat(stream.fileno())
            _require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                     (after.st_size, after.st_mtime_ns, after.st_ctime_ns))
    _verify(blocks, expected_split, expected_content_sha256, audited_tails)
    return blocks
