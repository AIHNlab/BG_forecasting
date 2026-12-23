"""Freeze ordinary least squares coefficients and collect paired validation results.

Private files only. Carry the separately recorded artifact SHA256 to inference,
and independently check both data digests, the scaler and the fitting source.
The fitted state has no training observations or identifiers.
"""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.partitions import HOLDOUT
from data.windows import HORIZONS, TrainingStats
from trainers.linear_batches import glucose_batches
from trainers.native_linear import Linear, _design
from trainers.native_run import validation_scenario
from trainers.origin_stats import ValidationRows, participant_stats


def _require(test):
    if not test:
        raise ValueError("Invalid linear reference, data or artifact identity")


def _info(cfg, stats, *, split, inputs, source, cohorts):
    names = sorted(cohorts)
    _require(names and not (set(names) & (HOLDOUT | {"global", "header"}))
             and len(names) == len(set(names))
             and all(re.fullmatch("[a-zA-Z0-9_]+", k) for k in names))
    for digest in (split, inputs, source):
        _require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest))
    _require(TrainingStats.from_state(stats).state() == stats)
    meta = dict(version="native-glucose-ols-1", rcond=1e-6, split=split, inputs=inputs,
                source=source, cohorts=names, settings=asdict(cfg), training_stats=stats)
    return np.frombuffer(json.dumps(meta, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8)


def _check(weights, cohorts):
    _require(set(weights) == {"global", *cohorts})
    for key, matrix in weights.items():
        _require(matrix.shape == (25,24) and matrix.dtype == np.float64)
        observed = np.isfinite(matrix).all(0)
        # A cohort measured every 15 minutes can lack some intermediate horizons.
        _require(observed[np.array(HORIZONS)-1].all()
                 and np.isnan(matrix[:, ~observed]).all()
                 and (key != "global" or observed.all()))


def freeze_linear(path, model, *, cohorts, **identity):
    """Publish exactly once in a private directory. Pin the returned digest externally."""
    path = Path(path)
    parent = path.parent.stat()
    _require(type(model) is Linear and parent.st_uid == os.getuid() and not parent.st_mode & 0o077)
    _check(model.weights, cohorts)
    header = _info(model.cfg, model.stats, cohorts=cohorts, **identity)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, header=header, **model.weights)
            tmp.flush()
            os.fsync(tmp.fileno())
            digest = sha256(Path(tmp.name).read_bytes()).hexdigest()
            os.link(tmp.name, path)
        finally:
            os.unlink(tmp.name)
    return digest


def load_linear(path, *, expected_sha256, cfg, stats, cohorts, **identity):
    """Use weights for the specified frozen experiment with no pickle deserialization."""
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20)
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == expected_sha256)
    header = _info(cfg, stats, cohorts=cohorts, **identity)
    with np.load(BytesIO(raw), allow_pickle=False) as bundle:
        _require(set(bundle.files) == {"header", "global", *cohorts}
                 and len(bundle.files) == len(set(bundle.files))
                 and bundle["header"].dtype == np.uint8
                 and np.array_equal(header, bundle["header"]))
        weights = {k:bundle[k] for k in bundle.files if k != "header"}
    _check(weights, cohorts)
    model = Linear.__new__(Linear)
    model.cfg, model.stats, model.weights = cfg, TrainingStats.from_state(stats).state(), weights
    for m in model.weights.values():
        m.flags.writeable = False
    return model


def reference_batches(model, data, *, source, batch_size=4096):
    """Yield deterministic forecasts in mg/dL. Only measured horizons enter the comparison."""
    _require(type(model) is Linear and source in ("global", "local", "persistence")
             and type(batch_size) is int and batch_size > 0
             and data.partition == "validation" and not data.augment and not data.withhold
             and data.cfg == model.cfg and data.stats.state() == model.stats
             and all(s.cohort in model.weights and s.partition == "validation"
                     and s.record.dataset not in HOLDOUT for s in data.series))
    if validation_scenario(data) is None and data.cfg.steps >= 25 and data.cfg.target_seconds < 150:
        batches = glucose_batches(data, batch_size, with_origins=True)
    else:
        batches = DataLoader(ValidationRows(data), batch_size=min(128, batch_size), shuffle=False)
    for batch in batches:
        if source == "persistence":
            x = batch["x"][:, -1, 0]
            _require(torch.isfinite(x).all() and not (x == -9).any() and not (x == -6).any())
            pred = (x * data.stats.scale[0] + data.stats.mean[0]).unsqueeze(1).expand(-1,24)
        else:
            x, _ = _design(batch)
            if source == "global":
                y = x @ model.weights["global"]
            else:
                names = np.asarray(batch["cohort"])
                y = np.empty((len(names),24), dtype=np.float64)
                for cohort in set(names):
                    idx = names == cohort
                    y[idx] = x[idx] @ model.weights[cohort]
            pred = torch.from_numpy(y)
        yield batch, pred


def reference_stats(model, data, *, source, batch_size=4096):
    return participant_stats(data, reference_batches(model, data, source=source, batch_size=batch_size))
