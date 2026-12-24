"""Report locked forecasts only after checking the model and the observations.

The caller owns authorization, visit inventory, immutable files and independent
receipts. Freeze FamilyDesign before prediction. Save the point digests at
inference before analysis. Never infer the expected pins from a submitted table.
This module loads no files and returns only population-level summaries.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
import re
import struct

import numpy as np

from data.windows import Settings, STEP, nearest
from trainers import paired_rmse
from trainers.forecast_family import SETTINGS, COMPARATORS
from trainers.frozen_outer_linear import _LinearBinding, _LinearPoints
from trainers.frozen_outer_points import _FrozenPoints, _PointBinding
from trainers.native import lstm_plan
from trainers.native_pilot import PLAN
from trainers.native_run import input_digest
from trainers.origin_stats import _text
from trainers.outer_family import _visit, outer_family, outer_support_pin
from trainers.outer_forecasts import _OuterRows
from trainers.paired_rmse import HORIZONS, ParticipantStats
from trainers.verified_validation import _scaler


_NEURAL = ("primary", "matched", "lstm")
_FAMILY = ("primary", *COMPARATORS)
_LINEAR = {"global_linear": "global", "local_linear": "local", "persistence": "persistence"}


def _require(ok):
    if not ok:
        raise ValueError("Unverified forecast family or inconsistent point statistics")


def _sha(*values):
    _require(all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in values))


def _positive(*values):
    _require(all(type(v) is int and v > 0 for v in values))


@dataclass(frozen=True)
class SelectionPin:
    package_sha256: str
    latest_sha256: str
    best_sha256: str
    validation_digest: str
    update: int
    best_update: int


@dataclass(frozen=True)
class PopulationPin:
    inputs: str
    support_sha256: str
    windows: int


@dataclass(frozen=True)
class FamilyDesign:
    """Independent study freeze. Seed 42 and the full input histories are fixed."""
    split: str
    inputs: str
    scaler_sha256: str
    train_windows: int
    validation_windows: int
    primary_mode: str
    primary: SelectionPin
    matched: SelectionPin
    lstm: SelectionPin
    linear_artifact_sha256: str
    linear_fit_source: str
    test: PopulationPin
    holdout: PopulationPin

    def digest(self):
        _require(self.primary_mode in ("full", "cgm"))
        _sha(self.split, self.inputs, self.scaler_sha256, self.linear_artifact_sha256,
             self.linear_fit_source)
        _positive(self.train_windows, self.validation_windows)
        for p in (self.primary, self.matched, self.lstm):
            _require(type(p) is SelectionPin)
            _sha(p.package_sha256, p.best_sha256, p.latest_sha256, p.validation_digest)
            _positive(p.update, p.best_update)
            _require(p.best_update <= p.update <= PLAN.max_updates)
        _require(self.primary.validation_digest == self.matched.validation_digest)
        for p in (self.test, self.holdout):
            _require(type(p) is PopulationPin)
            _sha(p.inputs, p.support_sha256)
            _positive(p.windows)
        _require(self.test.inputs != self.holdout.inputs
                 and self.test.support_sha256 != self.holdout.support_sha256)
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return sha256(b"outer-forecast-design-v1\0" + raw).hexdigest()


@dataclass(frozen=True, repr=False)
class ForecastPopulation:
    """One verified outer adapter and named prediction objects. Always private."""
    rows: _OuterRows
    points: dict


def _validate(role, population, design, pins):
    _require(type(population) is ForecastPopulation and type(population.rows) is _OuterRows)
    rows, points = population.rows, population.points
    expected = getattr(design, role)
    names = {*_FAMILY, "persistence"}
    if role == "test":
        names.add("local_linear")
    _require(rows.partition == role and rows.settings == Settings()
             and type(pins) is dict and type(points) is dict and set(pins) == set(points) == names
             and len(rows) == expected.windows and input_digest(rows.data) == expected.inputs
             and _scaler(rows.data.stats) == design.scaler_sha256
             and outer_support_pin(rows, partition=role) == expected.support_sha256)
    plans = dict(primary=replace(PLAN, mode=design.primary_mode),
                 matched=replace(PLAN, architecture="matched", mode="none"), lstm=lstm_plan(PLAN))
    for key in sorted(names):
        point = points[key]
        _sha(pins[key])
        if key in _NEURAL:
            _require(type(point) is _FrozenPoints and type(point.binding) is _PointBinding)
            b = point.binding
            s = getattr(design, key)
            settings = replace(Settings(), mask_probability=0.) if key == "lstm" else Settings()
            _require(b.plan == plans[key] and b.settings == settings
                     and b.train_windows == design.train_windows
                     and b.validation_windows == design.validation_windows
                     and b.batch_size == 32 and b.device in ("cpu", "cuda:0")
                     and all(getattr(b, k) == v for k, v in asdict(s).items())
                     and type(point.predictions) is np.ndarray
                     and point.predictions.dtype == np.float32)
        else:
            _require(type(point) is _LinearPoints and type(point.binding) is _LinearBinding)
            b = point.binding
            _require(b.source == _LINEAR[key] and b.minutes == HORIZONS
                     and b.scaler_sha256 == design.scaler_sha256 and b.batch_size == 4096
                     and b.artifact_sha256 == design.linear_artifact_sha256
                     and b.fit_source == design.linear_fit_source
                     and b.support_sha256 == expected.support_sha256)
        _require(b.partition == role and b.inputs == design.inputs and b.split == design.split
                 and b.outer_windows == len(rows) and b.outer_inputs == expected.inputs
                 and not point.predictions.flags.writeable)
        point.reverify(pins[key])


def _recount(population):
    # Independently reconstruct the scored horizon targets directly from
    # immutable native visits. The training/evaluation label is a float32
    # reading, while the support digest includes the full source precision.
    rows, points = population.rows, population.points
    groups = defaultdict(list)
    start = 0
    for s in rows.data.series:
        groups[s.cohort, s.record.person].append((s, start))
        start += len(s.origins)
    _require(start == len(rows))
    stats = {key: [] for key in points}
    absolute = defaultdict(list)
    for (name, person), visits in sorted(groups.items()):
        visits.sort(key=lambda pair: (pair[0].record.dataset, pair[0].record.visit))
        for j, h in enumerate(HORIZONS):
            digest = sha256(b"native-outer-v1\0")
            for field in (rows.partition, name, person):
                _text(digest, field)
            digest.update(struct.pack(">I", h))
            n = 0
            sums, deviations = defaultdict(list), defaultdict(list)
            for source, base in visits:
                count = _visit(digest, source, h)
                if not count:
                    continue
                desired = source.origins + (h // 5) * STEP
                ix = nearest(source.times, desired, source.cfg.target_seconds * 1e9)
                keep = np.flatnonzero(ix >= 0)
                _require(len(keep) == count)
                actual = source.values[ix[keep]].astype(np.float32).astype(np.float64)
                n += count
                for label, point in points.items():
                    column = h // 5 - 1 if label in _NEURAL else j
                    err = point.predictions[base + keep, column].astype(np.float64) - actual
                    _require(np.isfinite(err).all())
                    sums[label].append(math.fsum(np.square(err)))
                    deviations[label].append(math.fsum(np.abs(err)))
            if n:
                for label in points:
                    stats[label].append(ParticipantStats(name, person, h, math.fsum(sums[label]),
                                                         n, digest.hexdigest()))
                    absolute[label, name, h].append(math.fsum(deviations[label]) / n)
    # A valid array hash does not protect a downstream table. Reject a stale
    # or substituted participant table, and ignore cached aggregate reports.
    for label, point in points.items():
        _require(tuple(stats[label]) == point.participants)
    return stats, absolute


def verified_forecasts(*, purpose, design, expected_design_sha256, prediction_pins,
                       test, holdout):
    """Verify seed-42 model identities and rederive every forecast error.

    Both populations use original unmasked Settings for reference assembly.
    The LSTM prediction binding itself uses the dedicated zero-mask settings.
    The prediction pins have keys test and holdout, each with primary, matched,
    lstm, global_linear and persistence, plus local_linear for test only.
    """
    _require(purpose == "outer_frozen" and type(design) is FamilyDesign
             and type(prediction_pins) is dict and set(prediction_pins) == {"test", "holdout"})
    _sha(expected_design_sha256)
    _require(design.digest() == expected_design_sha256)
    _validate("test", test, design, prediction_pins["test"])
    _validate("holdout", holdout, design, prediction_pins["holdout"])
    groups = {"test": _recount(test), "holdout": _recount(holdout)}
    family = outer_family(test={k: groups["test"][0][k] for k in _FAMILY},
                          holdout={k: groups["holdout"][0][k] for k in _FAMILY},
                          expected_test_sha256=design.test.support_sha256,
                          expected_holdout_sha256=design.holdout.support_sha256)
    absolute, descriptive = {}, {}
    for setting, cohorts in SETTINGS:
        rows, deviations = groups["holdout" if setting == "holdout" else "test"]
        methods = {k: [r for r in block if r.cohort in cohorts] for k, block in rows.items()}
        absolute[setting], descriptive[setting] = {}, {}
        for arm, values in sorted(methods.items()):
            est = paired_rmse.absolute(values, expected_cohorts=cohorts)
            for cohort in cohorts:
                item = est["cohorts"][cohort]
                for j, h in enumerate(HORIZONS):
                    parts = deviations[arm, cohort, h]
                    _require(len(parts) == item["people"][j] > 0)
                    item[str(h)]["mae"] = math.fsum(parts) / len(parts)
                item["mean"]["mae"] = math.fsum(item[str(h)]["mae"] for h in HORIZONS) / 3
            for h in (*HORIZONS, "mean"):
                est["macro"][str(h)]["mae"] = math.fsum(
                    est["cohorts"][c][str(h)]["mae"] for c in cohorts) / len(cohorts)
            absolute[setting][arm] = est
            if arm not in _FAMILY:
                descriptive[setting][arm] = paired_rmse.compare(methods["primary"], values,
                                                                expected_cohorts=cohorts)
    return dict(units="mg/dL", seed=42, uncertainty="pointwise RMSE only",
                family=family, absolute=absolute, descriptive=descriptive)
