"""Private closed point artifacts. Use only in a trusted private directory.

Keep both pins independently at inference. The artifact pin also binds the
cached report and participant table. Neither pin authorizes evaluation or
replaces source verification and verified_forecasts' independent recount.
The format is a length-prefixed canonical JSON header then raw C-order values.
"""
from dataclasses import asdict, fields
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import struct
from tempfile import NamedTemporaryFile

import numpy as np

from data.windows import Settings
from trainers.frozen_outer_linear import _LinearBinding, _LinearPoints
from trainers.frozen_outer_points import _FrozenPoints, _PointBinding
from trainers.native import Plan
from trainers.paired_rmse import HORIZONS, ParticipantStats, _index


_PREFIX = struct.Struct("<8sI")
_MAGIC = b"BGPTS001"
_MAX_HEADER = 16 << 20
_ERROR = "Invalid or unavailable private point artifact"


def _require(ok):
    if not ok:
        raise ValueError(_ERROR)


def _pin(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def _report(value, depth=0):
    # JSON object keys alone would conflate 30 with "30".
    _require(depth <= 16)
    if type(value) is dict:
        _require(all(type(k) in (str, int) for k in value))
        return {"items": [[k, _report(v, depth+1)] for k, v in value.items()]}
    if type(value) in (list, tuple):
        return {"list" if type(value) is list else "tuple":
                [_report(v, depth+1) for v in value]}
    _require(type(value) in (int, float, bool, str, type(None)))
    return value


def _restore(value, depth=0):
    _require(depth <= 16)
    if type(value) is not dict:
        return value
    if "items" in value:
        return {k: _restore(v, depth+1) for k, v in value["items"]}
    if "list" in value:
        return [_restore(v, depth+1) for v in value["list"]]
    return tuple(_restore(v, depth+1) for v in value["tuple"])


def _typed(record, cls):
    _require(type(record) is cls)
    for field in fields(cls):
        value = getattr(record, field.name)
        if cls is Plan and field.name == "patience":
            _require(value is None or type(value) is int)
        else:
            _require(type(value) is field.type)


def _layout(cls, b):
    if cls is _FrozenPoints:
        _typed(b, _PointBinding)
        _typed(b.plan, Plan)
        _typed(b.settings, Settings)
        _require(b.device in ("cpu", "cuda:0") and b.train_windows > 0 and b.validation_windows > 0
                 and 0 < b.best_update <= b.update <= b.plan.max_updates)
        columns, dtype = 24, np.dtype("<f4")
    else:
        _require(cls is _LinearPoints)
        _typed(b, _LinearBinding)
        _require(b.source in ("global", "local", "persistence")
                 and (b.source != "local" or b.partition == "test")
                 and b.minutes == HORIZONS and all(type(m) is int for m in b.minutes))
        columns, dtype = 3, np.dtype("<f4" if b.source == "persistence" else "<f8")
    _require(b.partition in ("test", "holdout") and b.outer_windows > 0 and b.batch_size > 0)
    for key, value in vars(b).items():
        if key.endswith("_sha256") or key in ("inputs", "outer_inputs", "split", "fit_source"):
            _pin(value)
    return (b.outer_windows, columns), dtype


def _header(point, pin):
    _pin(pin)
    shape, dtype = _layout(type(point), point.binding)
    values = point.predictions
    _require(type(values) is np.ndarray and values.shape == shape and values.dtype == dtype
             and not values.flags.writeable
             and (type(point) is _LinearPoints or values.flags.c_contiguous)
             and type(point.report) is dict and type(point.participants) is tuple
             and point.participants and type(point.prediction_sha256) is str)
    point.reverify(pin)
    for row in point.participants:
        _typed(row, ParticipantStats)
        _pin(row.origin_fingerprint)
    _index(point.participants)
    state = dict(kind="neural" if type(point) is _FrozenPoints else "linear",
                 binding=asdict(point.binding), prediction_sha256=pin, report=_report(point.report),
                 participants=[asdict(row) for row in point.participants])
    raw = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    _require(len(raw) <= _MAX_HEADER)
    return _PREFIX.pack(_MAGIC, len(raw)) + raw


def save_points(path, points):
    """Publish once via a same-directory hard link. Return the whole-file SHA256."""
    try:
        path = Path(path)
        _require(type(points) in (_FrozenPoints, _LinearPoints))
        header = _header(points, points.prediction_sha256)
        values = points.predictions
        digest = sha256(header)
        with NamedTemporaryFile(dir=path.parent) as stream:
            os.fchmod(stream.fileno(), 0o600)
            _require(stream.write(header) == len(header))
            # Linear bindings permit strided views. Match their canonical row order.
            for start in range(0, len(values), 8192):
                block = memoryview(np.ascontiguousarray(values[start:start+8192])).cast("B")
                digest.update(block)
                _require(stream.write(block) == len(block))
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
        return digest.hexdigest()
    except FileExistsError:
        raise FileExistsError("Point artifact already exists") from None
    except Exception:
        raise ValueError(_ERROR) from None


def load_points(path, *, expected_artifact_sha256, expected_prediction_sha256):
    """Load one immutable array. Never infer either expected pin from the file."""
    try:
        _pin(expected_artifact_sha256)
        _pin(expected_prediction_sha256)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            _require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                     and info.st_uid == os.getuid())
            prefix = stream.read(_PREFIX.size)
            magic, size = _PREFIX.unpack(prefix)
            _require(magic == _MAGIC and 0 < size <= _MAX_HEADER)
            header = prefix + stream.read(size)
            state = json.loads(header[_PREFIX.size:].decode("ascii"))
            _require(state["prediction_sha256"] == expected_prediction_sha256)
            b = state["binding"]
            if state["kind"] == "neural":
                cls = _FrozenPoints
                b["plan"] = Plan(**b["plan"])
                b["settings"] = Settings(**b["settings"])
                binding = _PointBinding(**b)
            else:
                _require(state["kind"] == "linear")
                cls = _LinearPoints
                b["minutes"] = tuple(b["minutes"])
                binding = _LinearBinding(**b)
            shape, dtype = _layout(cls, binding)
            count = shape[0] * shape[1] * dtype.itemsize
            _require(info.st_size == len(header) + count)
            raw = stream.read(count)
            _require(len(raw) == count and not stream.read(1))
        digest = sha256(header)
        digest.update(raw)
        _require(digest.hexdigest() == expected_artifact_sha256)
        values = np.frombuffer(raw, dtype=dtype).reshape(shape)
        rows = tuple(ParticipantStats(**row) for row in state["participants"])
        point = cls(_restore(state["report"]), rows, values, binding, expected_prediction_sha256)
        # Reject duplicate keys, aliases, extra fields and noncanonical encodings.
        _require(_header(point, expected_prediction_sha256) == header)
        return point
    except Exception:
        raise ValueError(_ERROR) from None
