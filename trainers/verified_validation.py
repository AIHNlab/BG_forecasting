"""Read a pinned development pack for frozen validation. No training or scoring."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

import numpy as np

from data.windows import Series, Settings, TrainingStats, Windows, cohort
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import DATASETS, read_pack
from trainers.native import Plan, _check_separation, lstm_windows
from trainers.native_run import input_digest, validation_scenario
from trainers.stage_c import check_blocks


@dataclass(frozen=True)
class VerifiedValidation:
    validation: Windows
    original_inputs: str
    checkpoint_inputs: str
    validation_digest: str


def _require(ok):
    if not ok:
        raise ValueError("Development validation verification failed")


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _read(path, archive_sha256, split):
    # Walk components by descriptor. Never follow links, even in parent paths.
    path = Path(path)
    _require(path.name and ".." not in path.parts)
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(path.anchor or ".", directory)
        stack.callback(os.close, parent)
        for name in path.parts[int(path.is_absolute()):-1]:
            parent = os.open(name, directory, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        before = os.fstat(fd)
        _require(stat.S_ISREG(before.st_mode))
        with os.fdopen(fd, "rb", closefd=False) as stream:
            digest = sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
            _require(digest.hexdigest() == archive_sha256)
            stream.seek(0)
            blocks = read_pack(stream, split)
            after = os.fstat(fd)
            _require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                     (after.st_size, after.st_mtime_ns, after.st_ctime_ns))
    return blocks


def _scaler(stats):
    state = stats.state()
    TrainingStats.from_state(state)
    return sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def _series_ok(s, role, cfg):
    return (type(s) is Series and s.partition == role and s.cfg == cfg
            and s.record.dataset in DATASETS and s.cohort == cohort(s.record.dataset)
            and s.cadence == s.record.cadence // 5 and s.tz is None)


def _validation_digest(data):
    # Extend the checkpoint input digest without changing its historical format.
    # Windows uses withhold as a NumPy index. Even falsey 0 selects the glucose channel.
    _require(type(data) is Windows and data.partition == "validation" and not data.augment
             and type(data.withhold) is list and not data.withhold
             and validation_scenario(data) is None
             and data.cfg in (Settings(), replace(Settings(), mask_probability=0.))
             and {s.cohort for s in data.series} == DEVELOPMENT
             and all(_series_ok(s, "validation", data.cfg) and len(s.origins) for s in data.series))
    h = sha256(b"validation-windows-v1\0")
    h.update(input_digest(data).encode())
    h.update(_scaler(data.stats).encode())
    h.update(json.dumps(asdict(data.cfg), sort_keys=True).encode())

    def index(values):
        _require(values.ndim == 1 and values.dtype == np.int64)
        h.update(len(values).to_bytes(8, "big"))
        h.update(np.ascontiguousarray(values).view(np.uint8))

    index(data.ends)
    for s in data.series:
        index(s.starts)
        index(s.start)
    return h.hexdigest()


def reverify_validation(validation, expected_digest):
    """Immediately before inference, compare against a separately retained pin."""
    _require(_digest(expected_digest) and _validation_digest(validation) == expected_digest)


def read_verified_validation(path, *, archive_sha256, split, inputs, scaler_sha256,
                             train_windows, validation_windows, plan):
    """Supply independent SHA256 pins and counts. Return no training windows.

    inputs is input_digest(train, validation) on the original packed settings.
    scaler_sha256 hashes json.dumps(stats.state(), sort_keys=True).encode().
    Pass result.checkpoint_inputs as inputs to load_frozen_checkpoint. Save
    result.validation_digest independently for reverify_validation.
    """
    _require(isinstance(plan, Plan) and all(_digest(v) for v in
             (archive_sha256, split, inputs, scaler_sha256)))
    _require(all(type(n) is int and n > 0 for n in (train_windows, validation_windows)))
    blocks = _read(path, archive_sha256, split)
    check_blocks(blocks)
    cfg = Settings()
    for role, group in blocks.items():
        _require(all(_series_ok(s, role, cfg) for s in group))
    data = datasets(blocks)
    train, val = data["train"], data["validation"]
    _require(train.cfg == val.cfg == cfg and train.augment
             and type(train.withhold) is list and not train.withhold
             and train.stats is val.stats and _scaler(train.stats) == scaler_sha256)
    for role, count in (("train", train_windows), ("validation", validation_windows)):
        _require(len(data[role]) == count == sum(len(s.origins) for s in blocks[role]))
    _check_separation(train, val)
    original = input_digest(train, val)
    _require(original == inputs)
    checkpoint = original
    if plan.architecture == "lstm":
        # train_matched hashes after disabling masks. The current ordered digest
        # omits settings, so both hashes agree. Preserve the actual call order.
        train, val = lstm_windows(train), lstm_windows(val)
        checkpoint = input_digest(train, val)
    return VerifiedValidation(val, original, checkpoint, _validation_digest(val))
