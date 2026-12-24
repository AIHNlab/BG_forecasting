"""Private validation-only direct alarm policies.

Freeze from the clean ValidationOutput. Supply the independently verified run
binding and retain the returned SHA256 outside the artifact. Loading requires
both pins. Aggregate evidence cannot establish model or split provenance by
itself. A None cutoff means disabled, including for a score of one.
Re-freeze v1/v2 policies. Neither required complete stride-one validation
and a match between the actual prediction inputs and the external pin.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from trainers.validation_threshold import _DAY_NS, _feasible, _rank
from trainers.validation_predictions import GRID, PRIMARY, ValidationOutput, calibrate


_SCHEMA = "validation-head-5min-v3"
_COUNTS = ("people", "people_with_events", "eligible_events", "matched", "false_alerts")
_SUMMARY = {*_COUNTS, "eligible_person_days", "false_per_day", "sensitivity", "exposure_ns", "sensitivity_ratio"}
_GRID = tuple(i / 100 for i in range(101))
_PRIMARY = {"Ohio", "Tidepool_HCL150", "Tidepool_SAP100", "Glucobench_Weinstock", "T1DEXI"}


def _require(ok):
    if not ok:
        raise ValueError("Invalid alarm policy, binding or calibration evidence")


def _digest(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


@dataclass(frozen=True)
class PolicyBinding:
    package_sha256: str
    checkpoint_sha256: str
    validation_input_digest: str
    split_digest: str
    selected_update: int
    direction: str
    budget: float

    def __post_init__(self):
        for value in (self.package_sha256, self.checkpoint_sha256,
                      self.validation_input_digest, self.split_digest):
            _digest(value)
        _require(type(self.selected_update) is int and self.selected_update > 0)
        _require(type(self.direction) is str and self.direction in ("low", "high"))
        _require(type(self.budget) in (float, int) and self.budget in (.25, .5, 1.))
        object.__setattr__(self, "budget", float(self.budget))


@dataclass(frozen=True)
class FrozenPolicy:
    binding: PolicyBinding
    cutoff: float | None
    disabled: bool
    reason: str | None


def _canonical(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("ascii")


def _keys(obj, keys):
    _require(type(obj) is dict and obj.keys() == keys)


def _summary(row):
    for field in _COUNTS:
        _require(type(row[field]) is int and row[field] >= 0)
    people, positive, events, hits, false = (row[k] for k in _COUNTS)
    _require(people > 0 and positive <= min(people, events) and hits <= events)
    _require(bool(positive) == bool(events))
    ns, days, rate = row["exposure_ns"], row["eligible_person_days"], row["false_per_day"]
    _require(type(ns) is int and ns >= 0 and type(days) is float and days == ns / _DAY_NS)
    if ns:
        _require(type(rate) is float and rate == false * _DAY_NS / ns)
    else:
        _require(not events and not false and rate is None)
    sensitivity, ratio = row["sensitivity"], row["sensitivity_ratio"]
    if not events:
        _require(sensitivity is None and ratio is None)
        return None
    _require(type(ratio) is list and len(ratio) == 2 and all(type(n) is int for n in ratio)
             and 0 <= ratio[0] <= ratio[1] and ratio[1] > 0)
    value = Fraction(*ratio)
    _require(type(sensitivity) is float and sensitivity == float(value)
             and ratio == [value.numerator, value.denominator]
             and (value > 0) == bool(hits) and (value == 1) == (hits == events))
    return value


def _candidate(row, budget):
    _keys(row, _SUMMARY | {"threshold", "cohorts", "feasible"})
    macro = _summary(row)
    groups = row["cohorts"]
    _keys(groups, _PRIMARY)
    rates = []
    for group in groups.values():
        _keys(group, _SUMMARY)
        value = _summary(group)
        if value is not None:
            rates.append(value)
            if group["people_with_events"] == 1:
                _require(value == Fraction(group["matched"], group["eligible_events"]))
    for field in (*_COUNTS, "exposure_ns"):
        _require(row[field] == sum(g[field] for g in groups.values()))
    if rates:
        _require(macro == sum(rates, Fraction()) / len(rates))
    _require(row["feasible"] is _feasible(row, budget))
    return tuple(tuple(g[k] for k in (*_COUNTS[:3], "exposure_ns"))
                 for _, g in sorted(groups.items()))


def _verify(evidence, binding):
    _keys(evidence, {"direction", "false_alerts_per_day", "disabled", "reason",
                     "selected", "candidates"})
    _require(evidence["direction"] == binding.direction and
             type(evidence["false_alerts_per_day"]) is float and
             evidence["false_alerts_per_day"] == binding.budget)
    grid = evidence["candidates"]
    _require(type(grid) is list and len(grid) == len(_GRID))
    population = None
    for cutoff, row in zip(_GRID, grid):
        current = _candidate(row, binding.budget)
        _require(type(row["threshold"]) is float and row["threshold"] == cutoff)
        _require(population is None or population == current)
        population = current
    feasible = [r for r in grid if r["feasible"]]
    reason = None
    if not grid[0]["eligible_person_days"]:
        reason = "no_exposure"
    elif not grid[0]["eligible_events"]:
        reason = "no_events"
    elif not feasible:
        reason = "no_feasible_cutoff"
    elif not any(r["matched"] for r in feasible):
        reason = "no_detections"
    _require(evidence["reason"] == reason and evidence["disabled"] is (reason is not None))
    selected = evidence["selected"]
    if reason is None:
        winner = max(feasible, key=_rank)
        _require(_canonical(selected) == _canonical(winner))
    else:
        _require(_candidate(selected, binding.budget) == population)
        _require(selected["threshold"] is None and not selected["matched"] and not selected["false_alerts"])
    return FrozenPolicy(binding, selected["threshold"], reason is not None, reason)


def _private(path):
    path = Path(path)
    parent = path.parent.stat()
    _require(stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.getuid() and not parent.st_mode & 0o077)
    return path


def freeze_policy(path, output, *, binding, evidence=None):
    """Recompute calibration on clean validation and optionally check an earlier report.

    Publish once into an existing private directory. Return the artifact SHA256.
    """
    path = _private(path)
    _require(type(binding) is PolicyBinding and type(output) is ValidationOutput)
    _require(output.scenario is None and GRID == _GRID and PRIMARY == _PRIMARY)
    # The inference pass computed this pin from the actual validation windows.
    # calibrate also rechecks the bound visits before selecting a threshold.
    _require(output._input_digest == binding.validation_input_digest)
    rows = output.visits.get(("head", binding.direction))
    _require(type(rows) is list and all(v.partition == "validation" and v.scenario is None
                                       for _, v in rows))
    result = calibrate(output, binding.direction, budget=binding.budget)
    if evidence is not None:
        _require(_canonical(result) == _canonical(evidence))
    _verify(result, binding)
    raw = _canonical(dict(schema=_SCHEMA, binding=asdict(binding), evidence=result))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(name, path)  # Atomic publication, including against racing writers.
        finally:
            os.unlink(name)
    return sha256(raw).hexdigest()


def load_policy(path, *, expected_sha256, binding):
    """Check the external pins, canonical bytes and aggregate decision before use."""
    _digest(expected_sha256)
    _require(type(binding) is PolicyBinding)
    path = _private(path)
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077)
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == expected_sha256)
    doc = json.loads(raw)
    _keys(doc, {"schema", "binding", "evidence"})
    if doc["schema"] in ("validation-head-5min-v1", "validation-head-5min-v2"):
        raise ValueError("Legacy alarm policy. Re-freeze from complete validation.")
    _require(raw == _canonical(doc) and doc["schema"] == _SCHEMA)
    _require(_canonical(doc["binding"]) == _canonical(asdict(binding)))
    return _verify(doc["evidence"], binding)
