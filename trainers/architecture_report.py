"""Supplementary paired point forecasts for one prespecified architecture comparison.

Freeze ArchitectureDesign.digest() independently before inference. The caller
authenticates source packages, runtime, training and visit inventories and the
validation-only choice of native reconstruction mode. Frozen checkpoint replay
verifies the full validation history and earliest strict minimum. Only the
selected step and segment endpoint are visible here. Keep the four original
predict_frozen_points receipts independently of the submitted populations.
Use the same frozen arms across comparisons. Never use outer results to select.
"""
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
import json

from data.windows import Settings
from trainers.ablation_report import _paired
from trainers.forecast_family import SETTINGS
from trainers.frozen_outer_points import _FrozenPoints, _PointBinding
from trainers.native import Plan, timexer_plan
from trainers.native_pilot import PLAN
from trainers.outer_forecasts import _OuterRows
from trainers.paired_rmse import compare
from trainers.verified_forecasts import (ForecastPopulation, PopulationPin, SelectionPin,
                                         _positive, _sha)


_END = 1_662_500
_DUE = (*range(83_129, _END, 83_129), _END)
_WINDOWS = Settings()
_FORECAST = replace(PLAN, mode="none", optimize_alarms=False)
_TIMEXER = timexer_plan(PLAN)
# train_matched keeps the default optimize_alarms flag. Only native reads it.
_MATCHED = replace(PLAN, architecture="matched", mode="none")


def _require(ok):
    if not ok:
        raise ValueError("Invalid supplementary architecture comparison")


def _exact(value, expected):
    # Dataclass equality by itself accepts 1 in place of True, or 42.0 for 42.
    return (type(value) is type(expected)
            and all(type(getattr(value, f.name)) is type(getattr(expected, f.name))
                    for f in fields(expected)) and value == expected)


def _scope(reference, challenger):
    if _exact(reference, PLAN) or _exact(reference, replace(PLAN, mode="cgm")):
        _require(_exact(challenger, _TIMEXER))
        return "full_systems"
    _require(_exact(reference, _FORECAST)
             and (_exact(challenger, _TIMEXER) or _exact(challenger, _MATCHED)))
    return "architecture_packages"


@dataclass(frozen=True)
class ArchitectureDesign:
    split: str
    inputs: str
    scaler_sha256: str
    train_windows: int
    validation_windows: int
    test: PopulationPin
    holdout: PopulationPin
    reference_plan: Plan
    challenger_plan: Plan
    reference: SelectionPin
    challenger: SelectionPin
    device: str = "cpu"

    # _paired calls the right arm control. Preserve the real plan and pins.
    @property
    def control_plan(self):
        return self.challenger_plan

    @property
    def control(self):
        return self.challenger

    def digest(self):
        _scope(self.reference_plan, self.challenger_plan)
        _require(PLAN.seed == 42 and PLAN.cycle_updates == _END and PLAN.batches_per_epoch == 83_129
                 and _WINDOWS.steps == 2280 and _WINDOWS.mask_probability == .1
                 and type(self.device) is str and self.device in ("cpu", "cuda:0"))
        _sha(self.split, self.inputs, self.scaler_sha256)
        _positive(self.train_windows, self.validation_windows)
        for p in (self.test, self.holdout):
            _require(type(p) is PopulationPin)
            _sha(p.inputs, p.support_sha256)
            _positive(p.windows)
        _require(len({self.inputs, self.test.inputs, self.holdout.inputs}) == 3
                 and self.test.support_sha256 != self.holdout.support_sha256)
        a, b = self.reference, self.challenger
        for s in (a, b):
            _require(type(s) is SelectionPin)
            _sha(s.package_sha256, s.latest_sha256, s.best_sha256, s.validation_digest)
            _positive(s.update, s.best_update)
            _require(s.update == _END and s.best_update in _DUE)
        # A source package can serve both arms. Checkpoints must be distinct.
        _require(a.validation_digest == b.validation_digest
                 and len({a.latest_sha256, a.best_sha256, b.latest_sha256, b.best_sha256}) == 4)
        payload = [asdict(self), asdict(_WINDOWS), _DUE]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(b"architecture-design-v1\0" + raw.encode()).hexdigest()


def _verified_pair(role, population, design, pins):
    _require(type(population) is ForecastPopulation and type(population.rows) is _OuterRows
             and _exact(population.rows.settings, _WINDOWS)
             and type(population.points) is dict and type(pins) is dict
             and set(population.points) == set(pins) == {"reference", "challenger"})
    for name, point in population.points.items():
        _require(type(point) is _FrozenPoints and type(point.binding) is _PointBinding
                 and _exact(point.binding.plan, getattr(design, name + "_plan"))
                 and _exact(point.binding.settings, _WINDOWS) and point.binding.device == design.device)

    def aliases(items):
        return dict(reference=items["reference"], control=items["challenger"])

    # Recheck full receipts, measured origins and participant SSE. Both
    # neural arms use 24 columns, even when the architecture is TimeXer.
    return _paired(role, ForecastPopulation(population.rows, aliases(population.points)),
                   design, aliases(pins))


def architecture_report(*, purpose, design, expected_design_sha256, prediction_pins, test, holdout):
    """Use reference/challenger for both populations and each role's receipts."""
    _sha(expected_design_sha256)
    _require(purpose == "outer_frozen" and type(design) is ArchitectureDesign
             and design.digest() == expected_design_sha256 and type(prediction_pins) is dict
             and set(prediction_pins) == {"test", "holdout"})
    groups = {role: _verified_pair(role, pop, design, prediction_pins[role])
              for role, pop in (("test", test), ("holdout", holdout))}
    settings = {}
    for setting, cohorts in SETTINGS:
        pair = groups["holdout" if setting == "holdout" else "test"]
        a, b = ([r for r in arm if r.cohort in cohorts] for arm in pair)
        settings[setting] = compare(a, b, expected_cohorts=cohorts, draws=10000, seed=42)

    def recipe(p):
        return dict(architecture=p.architecture, mode=p.mode,
                    alarms=p.architecture == "native" and p.optimize_alarms)

    scope = _scope(design.reference_plan, design.challenger_plan)
    interpretation = (
        "Architecture and auxiliary supervision differ together. This comparison cannot "
        "isolate their contributions." if scope == "full_systems" else
        "The architecture packages share point loss and training masking. This comparison "
        "cannot isolate individual architectural components.")
    return dict(units="mg/dL", metric="RMSE", contrast="reference minus challenger",
                training_seed=42, updates=_END, history_steps=_WINDOWS.steps,
                training_mask_probability=_WINDOWS.mask_probability,
                reference=recipe(design.reference_plan), challenger=recipe(design.challenger_plan),
                uncertainty="descriptive pointwise paired participant bootstrap",
                scope=scope, interpretation=interpretation, settings=settings)
