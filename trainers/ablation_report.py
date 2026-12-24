"""Descriptive paired errors for one prespecified native training contrast.

Freeze AblationDesign.digest() independently before inference. Authenticate
both source packages (including equivalence outside the named change), data
and runtime upstream. Retain the four predict_frozen_points receipts at
inference. Never derive expected pins from the submitted objects. No scoring
of alarms, perturbed inputs, model selection or confirmatory testing.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
import json
import math

import numpy as np

from data.windows import Settings
from trainers.forecast_family import SETTINGS
from trainers.frozen_outer_points import _FrozenPoints, _PointBinding
from trainers.native import Plan
from trainers.native_pilot import PLAN
from trainers.native_run import input_digest
from trainers.outer_family import outer_support_pin
from trainers.outer_forecasts import _OuterRows
from trainers.paired_rmse import HORIZONS, _index, compare
from trainers.verified_forecasts import (ForecastPopulation, PopulationPin, SelectionPin,
                                         _positive, _recount, _sha)
from trainers.verified_validation import _scaler


def _require(ok):
    if not ok:
        raise ValueError("Unverified native ablation or unmatched support")


def _exact(actual, expected, *, varying=()):
    # Dataclass equality treats True, 1 and 1.0 as equal. Even fields allowed
    # to vary in the design must retain the canonical scalar type.
    if type(actual) is not type(expected) or any(
            type(getattr(actual, f.name)) is not type(getattr(expected, f.name))
            for f in fields(expected)):
        return False
    if varying:
        expected = replace(expected, **{name: getattr(actual, name) for name in varying})
    return actual == expected


def _change(a, b):
    for p in (a, b):
        _require(_exact(p, PLAN, varying=("seed", "mode", "optimize_alarms", "ablation"))
                 and p.seed in (42, 43, 44))
    _require(a.seed == b.seed)
    if a.mode != b.mode and a.optimize_alarms != b.optimize_alarms:
        _require(a.mode in ("full", "cgm") and a.optimize_alarms and a.ablation == "none"
                 and b == replace(a, mode="none", optimize_alarms=False))
        return "joint_auxiliary_objectives"
    if a.mode != b.mode:
        _require(replace(a, mode=b.mode) == b)
        return "reconstruction_objective"
    if a.optimize_alarms != b.optimize_alarms:
        _require(replace(a, optimize_alarms=b.optimize_alarms) == b)
        return "alarm_objective"
    _require(a.ablation == "none" and b.ablation != "none")
    return b.ablation


@dataclass(frozen=True)
class AblationDesign:
    split: str
    inputs: str
    scaler_sha256: str
    train_windows: int
    validation_windows: int
    test: PopulationPin
    holdout: PopulationPin
    reference_plan: Plan
    control_plan: Plan
    reference: SelectionPin
    control: SelectionPin

    def digest(self):
        _change(self.reference_plan, self.control_plan)
        _sha(self.split, self.inputs, self.scaler_sha256)
        _positive(self.train_windows, self.validation_windows)
        for p in (self.test, self.holdout):
            _require(type(p) is PopulationPin)
            _sha(p.inputs, p.support_sha256)
            _positive(p.windows)
        _require(self.test.inputs != self.holdout.inputs
                 and self.test.support_sha256 != self.holdout.support_sha256)
        a, b = self.reference, self.control
        for s in (a, b):
            _require(type(s) is SelectionPin)
            _sha(s.package_sha256, s.latest_sha256, s.best_sha256, s.validation_digest)
            _positive(s.update, s.best_update)
            _require(s.best_update <= s.update <= PLAN.max_updates and
                     (s.best_update % PLAN.batches_per_epoch == 0
                      or s.best_update % PLAN.cycle_updates == 0 or s.best_update == PLAN.max_updates))
        _require(a.update == b.update and a.validation_digest == b.validation_digest
                 and len({a.latest_sha256, b.latest_sha256, a.best_sha256, b.best_sha256}) == 4)
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(b"native-ablation-design-v1\0" + raw.encode()).hexdigest()


def _paired_recount(role, population, design, pins):
    _require(type(population) is ForecastPopulation and type(population.rows) is _OuterRows)
    rows, points = population.rows, population.points
    pop = getattr(design, role)
    settings = Settings()
    _require(type(points) is dict and type(pins) is dict
             and set(points) == set(pins) == {"reference", "control"}
             and rows.partition == role and _exact(rows.settings, settings)
             and _exact(rows.data.cfg, settings) and all(_exact(s.cfg, settings) for s in rows.data.series)
             and len(rows) == pop.windows
             and outer_support_pin(rows, partition=role) == pop.support_sha256
             and input_digest(rows.data) == pop.inputs and _scaler(rows.data.stats) == design.scaler_sha256)
    for name, point in points.items():
        _sha(pins[name])
        _require(type(point) is _FrozenPoints and type(point.binding) is _PointBinding
                 and type(point.predictions) is np.ndarray and point.predictions.dtype == np.float32
                 and not point.predictions.flags.writeable)
        b = point.binding
        _positive(b.train_windows, b.validation_windows, b.outer_windows, b.batch_size,
                  b.update, b.best_update)
        _require(b.partition == role and b.split == design.split and b.inputs == design.inputs
                 and b.train_windows == design.train_windows and b.validation_windows == design.validation_windows
                 and b.outer_inputs == pop.inputs and b.outer_windows == pop.windows
                 and type(b.plan) is Plan and _exact(b.plan, getattr(design, name + "_plan"))
                 and _exact(b.settings, settings)
                 and b.batch_size == 32 and b.device in ("cpu", "cuda:0")
                 and all(getattr(b, k) == v for k, v in asdict(getattr(design, name)).items()))
        point.reverify(pins[name])
    _require(points["reference"].binding.device == points["control"].binding.device)
    # _recount selects 24-column neural indexing by label. These internal
    # aliases only select columns 5/11/23 after both plan identities pass.
    return _recount(ForecastPopulation(rows, {"primary": points["reference"],
                                              "matched": points["control"]}))


def _paired(role, population, design, pins):
    stats, _ = _paired_recount(role, population, design, pins)
    return stats["primary"], stats["matched"]


def _verify_design(purpose, design, expected_design_sha256, prediction_pins):
    _sha(expected_design_sha256)
    _require(purpose == "outer_frozen" and type(design) is AblationDesign
             and design.digest() == expected_design_sha256 and type(prediction_pins) is dict
             and set(prediction_pins) == {"test", "holdout"})


def ablation_report(*, purpose, design, expected_design_sha256, prediction_pins, test, holdout):
    """Both ForecastPopulation.points and each role's pins use reference/control."""
    _verify_design(purpose, design, expected_design_sha256, prediction_pins)
    groups = {role: _paired(role, pop, design, prediction_pins[role])
              for role, pop in (("test", test), ("holdout", holdout))}
    settings = {}
    for setting, cohorts in SETTINGS:
        pair = groups["holdout" if setting == "holdout" else "test"]
        a, b = ([r for r in arm if r.cohort in cohorts] for arm in pair)
        settings[setting] = compare(a, b, expected_cohorts=cohorts, draws=10000, seed=42)
    ref, ctl = design.reference_plan, design.control_plan

    def recipe(p):
        return dict(mode=p.mode, alarms=p.optimize_alarms, ablation=p.ablation)

    report = dict(units="mg/dL", contrast="reference minus control", training_seed=ref.seed,
                  change=_change(ref, ctl), reference=recipe(ref), control=recipe(ctl),
                  uncertainty="descriptive pointwise paired participant bootstrap", settings=settings)
    if report["change"] == "joint_auxiliary_objectives":
        report["interpretation"] = (
            "The joint effect of reconstruction and alarm supervision cannot identify "
            "the contribution of either loss separately.")
    return report


def _metadata_cell(people, windows, reference, control):
    reduction = {k: None if v == 0 else 100 * (v - reference[k]) / v for k, v in control.items()}
    return dict(people=people, windows=windows, with_metadata=reference,
                without_metadata=control, reduction_percent=reduction)


def _metadata_cohorts(stats, deviations):
    left, right = _index(stats["primary"]), _index(stats["matched"])
    _require(left.keys() == right.keys())
    groups = defaultdict(list)
    for key in left:
        _require(left[key][:2] == right[key][:2])
        name, _, h = key
        groups[name, h].append(key)

    def errors(keys, index, values):
        _require(len(values) == len(keys))
        return dict(rmse=math.fsum(index[k][2] for k in keys) / len(keys),
                    mae=math.fsum(values) / len(keys))

    cohorts = {}
    for (name, h), keys in groups.items():
        cohorts.setdefault(name, {})[str(h)] = _metadata_cell(
            len(keys), sum(left[k][0] for k in keys),
            errors(keys, left, deviations["primary", name, h]),
            errors(keys, right, deviations["matched", name, h]))
    return cohorts


def _metadata_macro(cells):
    def aggregate(arm):
        return {metric: math.fsum(c[arm][metric] for c in cells) / len(cells)
                for metric in ("rmse", "mae")}

    return _metadata_cell(sum(c["people"] for c in cells), sum(c["windows"] for c in cells),
                          aggregate("with_metadata"), aggregate("without_metadata"))


def metadata_effect_report(*, purpose, design, expected_design_sha256, prediction_pins, test, holdout):
    """Compare the original seed-42 native fit with its retrained no_metadata control.

    Supply the same independent pins and reference/control roles as ablation_report.
    For each horizon pool visits within people, average people within cohorts,
    then average cohorts equally within each setting. Positive percentages favor
    metadata. An exactly zero aggregate control error gives an undefined reduction.
    Setting counts sum matched cohort-specific people and measured windows.
    """
    _verify_design(purpose, design, expected_design_sha256, prediction_pins)
    ref = design.reference_plan
    _require(ref in (PLAN, replace(PLAN, mode="cgm"))
             and design.control_plan == replace(ref, ablation="no_metadata"))
    groups = {role: _metadata_cohorts(*_paired_recount(role, pop, design, prediction_pins[role]))
              for role, pop in (("test", test), ("holdout", holdout))}
    settings = {}
    for setting, names in SETTINGS:
        group = groups["holdout" if setting == "holdout" else "test"]
        cohorts = {name: group[name] for name in names}
        macro = {str(h): _metadata_macro([c[str(h)] for c in cohorts.values()]) for h in HORIZONS}
        settings[setting] = dict(cohorts=cohorts, macro=macro)
    return dict(units="mg/dL", training_seed=ref.seed, reconstruction=ref.mode,
                change="no_metadata", horizons_minutes=list(HORIZONS), settings=settings,
                reduction_formula="100 * (without_metadata - with_metadata) / without_metadata")
