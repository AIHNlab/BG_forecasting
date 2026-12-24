"""Read-only CPU verification of a completed development segment for validation.

Only use an immutable, independently authenticated copy of latest.pt and
best.pt. A matching source-manifest digest identifies the declared training
package; it does not authenticate the checkpoint files themselves.
"""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
import stat

import numpy as np
import torch

from data.partitions import HOLDOUT
from data.windows import TrainingStats, cohort
from pipeline.native_data import DEVELOPMENT, SOURCES
from trainers.native import Plan, build, check_ablation_weights, checkpoint_plan
from trainers.native_run import Selection


def _require(ok, field):
    if not ok:
        raise ValueError("Frozen checkpoint mismatch: " + field)


def _finite(value):
    if isinstance(value, torch.Tensor):
        return value.device.type == "cpu" and torch.isfinite(value).all().item()
    if isinstance(value, dict):
        return all(_finite(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(x) for x in value)
    return not isinstance(value, float) or math.isfinite(value)


def _vector(values, size=3):
    return (isinstance(values, list) and len(values) == size and
            all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values))


def _selection(state, plan, update, expected):
    # Reproduce the actual validation schedule, including a cycle ending
    # between epochs. Selection.observe keeps the earliest exact tie.
    due = set(range(plan.batches_per_epoch, update + 1, plan.batches_per_epoch))
    due.update(range(plan.cycle_updates, update + 1, plan.cycle_updates))
    if update == plan.max_updates:
        due.add(update)
    history = state["history"]
    _require(history and [r["update"] for r in history] == sorted(due), "validation schedule")
    selection = Selection()
    selected = None
    for report in history:
        step = report["update"]
        end = step % plan.cycle_updates == 0
        rows = report["cohorts"]
        _require(not selection.stopped and report["cycle_end"] is end and set(rows) == expected,
                 "validation coverage")
        for row in rows.values():
            _require(_vector(row["rmse"]) and _vector(row["mae"]), "cohort metrics")
            for counts in (row["people"], row["windows"]):
                _require(len(counts) == 3 and all(type(n) is int and n > 0 for n in counts),
                         "horizon coverage")
            _require(all(n <= w for n, w in zip(row["people"], row["windows"])), "counts")
        means = np.mean([r["rmse"] for r in rows.values()], axis=0)
        _require(_vector(report["rmse"]) and np.array_equal(means, report["rmse"])
                 and report["score"] == float(means.mean()), "validation score")
        alarm = report["alarm_bce"]
        trained = plan.architecture == "native" and plan.optimize_alarms
        _require(_vector(alarm, 2) if trained else alarm is None,
                 "alarm metric")
        if selection.observe(report["score"], step, cycle_end=end,
                             patience=plan.patience, min_delta=plan.min_delta):
            selected = report
    # Selection uses +inf as a deliberate unset/reset sentinel. Compare it
    # to the replay instead of treating it as a reported measurement.
    _require(asdict(selection) == state["selection"], "selection")
    # fit checks early stopping before the absolute cap. A replay that stops
    # cannot authorize any further optimizer steps, even before another check.
    if selection.stopped:
        _require(history[-1]["update"] == update, "updates after early stop")
    status = ("early_stop" if selection.stopped else
              "complete" if update == plan.max_updates else "paused")
    _require(state["status"] == status, "segment boundary")
    return selected


def _timexer_version(state):
    """Validate the training record independently of the evaluator checkout."""
    version = state.get("version")
    _require(type(version) is dict and version.keys() == {"commit", "dirty"}, "TimeXer version")
    commit, dirty = version["commit"], version["dirty"]
    _require((commit is None and dirty is None) or
             (type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit) and type(dirty) is bool),
             "TimeXer version")
    return commit, dirty


def _stamp(path):
    s = path.lstat()
    _require(stat.S_ISREG(s.st_mode) and s.st_size > 0, "snapshot file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def load_frozen_checkpoint(snapshot, validation, *, plan, package_sha256, split, inputs,
                           train_windows, validation_windows, update, best_update,
                           expected=DEVELOPMENT, purpose="validation_frozen"):
    """Return an eval-only CPU model with gradients disabled. No scoring or writes.

    Supply independent expected values, never inferred from this checkpoint:
    plan is the exact Plan; package_sha256 hashes the approved SHA256SUMS;
    split and inputs are the source split and ordered input_digest(train, val)
    for the original training pack. Pass both window counts, the planned
    actual closed segment endpoint (update), the selected validation step (best_update),
    and the expected cohort set. The unaugmented validation Windows supplies
    the expected settings and independently frozen training statistics. Use
    lstm_windows for LSTM. The original ordered digest cannot be recomputed
    from validation alone. Only the validation_frozen use case is supported.
    """
    _require(purpose == "validation_frozen", "scope or plan")
    return _load_verified_snapshot(snapshot, validation, plan=plan, package_sha256=package_sha256,
                                   split=split, inputs=inputs, train_windows=train_windows,
                                   validation_windows=validation_windows, update=update,
                                   best_update=best_update, expected=expected, pins=None)


def _load_verified_snapshot(snapshot, validation, *, plan, package_sha256, split, inputs,
                            train_windows, validation_windows, update, best_update, expected, pins):
    """Shared selection checks always use validation, never outer windows."""
    _require(isinstance(plan, Plan), "scope or plan")
    _require(all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
                 for v in (package_sha256, split, inputs)), "identity")
    _require(all(type(n) is int and n > 0 for n in
                 (train_windows, validation_windows, update, best_update))
             and best_update <= update <= plan.max_updates, "expected counts or steps")
    expected = set(expected)
    _require(expected and expected <= DEVELOPMENT and validation.partition == "validation"
             and not validation.augment and not validation.withhold
             and len(validation) == validation_windows
             and {s.cohort for s in validation.series} == expected, "validation windows")
    for s in validation.series:
        _require(s.partition == "validation" and s.cfg == validation.cfg
                 and s.record.dataset in SOURCES and s.record.dataset not in HOLDOUT
                 and s.cohort == cohort(s.record.dataset), "validation series")
    stats = validation.stats.state()
    TrainingStats.from_state(stats)
    required = dict(package_sha256=package_sha256, objective=plan.objective, split=split, inputs=inputs,
                    train_windows=train_windows, validation_windows=validation_windows,
                    settings=asdict(validation.cfg), stats=stats)
    root = Path(snapshot)
    _require(root.is_dir() and not root.is_symlink(), "snapshot directory")
    paths = (root / "latest.pt", root / "best.pt")
    stamps = [_stamp(p) for p in paths]
    if pins is None:
        latest, saved = (torch.load(p, map_location="cpu", weights_only=True) for p in paths)
    else:
        # Authenticate both files before decoding either. Deserialize exactly
        # those immutable bytes, even if a path is replaced during verification.
        payloads = [p.read_bytes() for p in paths]
        _require(tuple(sha256(raw).hexdigest() for raw in payloads) == pins, "snapshot hashes")
        latest, saved = (torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
                         for raw in payloads)
        del payloads
    _require(stamps == [_stamp(p) for p in paths], "snapshot changed")
    config = latest["config"]
    _require(all(config[k] == v for k, v in required.items()), "configuration")
    _require(checkpoint_plan(config["plan"]) == asdict(plan), "plan")
    _require(latest["update"] == update
             and latest["draws"] == update * plan.batch_size
             and latest["performance"][-1]["update"] == update, "segment boundary")
    _require(all(_finite(v) for k, v in latest.items() if k != "selection"), "nonfinite state")
    report = _selection(latest, plan, update, expected)
    best = latest["best"]
    _require(best and report["update"] == best_update == best["update"]
             and best["report"] == report and best["epoch"] == (best_update - 1) // plan.batches_per_epoch
             and best["draws"] == best_update * plan.batch_size
             and all(best[k] == v for k, v in config.items()), "selected checkpoint")
    if plan.architecture == "timexer":
        _require(_timexer_version(latest) == _timexer_version(best) == _timexer_version(saved),
                 "TimeXer version")
        # This new arm has no legacy field omissions. Dict equality alone
        # accepts e.g. channel_tokens=1 or encoder_layers=True.
        for key, fields in (("plan", asdict(plan)), ("settings", required["settings"])):
            for metadata in (config, best, saved):
                raw = metadata[key]
                _require(type(raw) is dict and raw.keys() == fields.keys() and
                         all(type(raw[k]) is type(v) and raw[k] == v for k, v in fields.items()),
                         "TimeXer " + key)
    weights = saved.pop("model")
    _require(saved == {k: v for k, v in best.items() if k != "model"}, "best metadata")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = build(validation, plan)
    template = model.state_dict()
    for state in (latest["model"], best["model"], weights):
        _require(state.keys() == template.keys() and all(
            state[k].dtype == t.dtype and state[k].shape == t.shape for k, t in template.items()),
            "model schema")
        check_ablation_weights(plan, state)
    _require(all(torch.equal(weights[k], best["model"][k]) for k in template), "best weights")
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)
