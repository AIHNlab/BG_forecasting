"""Absolute point errors for naturally incomplete recent CGM histories only.

Before inference, independently approve the primary arm and closed cycle,
RecentDesign.digest(), and both pipeline.recent_coverage pins. Authenticate
the source package and its commit, immutable snapshot, raw source inventory,
cleaning, development archive and runtime externally. Supply the unchanged
read_verified_validation result. Confirm validation support against the pack
upstream. Here we verify count stability across the history and replay
the earliest strict validation minimum, but cannot establish which candidate
was chosen as primary or authenticate the provenance of the approval itself.

For each role separately, call predict_recent with purpose="recent_frozen".
Keep the returned object private and retain its prediction_sha256 separately
at production. Supply that receipt to recent_report with the original inputs.
Only the latter returns aggregate statistics. Keep all inputs immutable. No
fitting, alarm scoring, population pooling or confirmatory comparisons.
"""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.windows import HORIZONS, STEP, Settings, nearest
from pipeline.native_data import DEVELOPMENT
from pipeline.outer_manifest import _json
from pipeline.recent_coverage import RecentRows, verify_recent_coverage
from trainers.ablation_report import _exact
from trainers.frozen_checkpoint import _load_verified_snapshot
from trainers.native import Plan, checkpoint_plan, forward
from trainers.native_pilot import PLAN
from trainers.outer_chronos import full_prediction_digest
from trainers.outer_predict import _check_model, _cpu_output, _execution, _ordered
from trainers.resume_state import _same
from trainers.verified_forecasts import SelectionPin, _positive, _sha
from trainers.verified_validation import VerifiedValidation, _scaler, reverify_validation


def _require(ok):
    if not ok:
        raise ValueError("Invalid frozen recent-history diagnostic")


@dataclass(frozen=True, repr=False)
class RecentDesign:
    """One primary selection and one runtime for both independent roles."""
    plan: Plan
    primary: SelectionPin
    split: str
    inputs: str
    scaler_sha256: str
    train_windows: int
    validation_windows: int
    content_sha256: str
    test_coverage_sha256: str
    holdout_coverage_sha256: str
    device: str

    def digest(self):
        p, s = self.plan, self.primary
        _require(_exact(p, PLAN, varying=("mode",)) and p.mode in ("full", "cgm")
                 and type(s) is SelectionPin and type(self.device) is str
                 and self.device in ("cpu", "cuda:0"))
        _sha(self.split, self.inputs, self.scaler_sha256, self.content_sha256,
             self.test_coverage_sha256, self.holdout_coverage_sha256, s.package_sha256,
             s.latest_sha256, s.best_sha256, s.validation_digest)
        _positive(self.train_windows, self.validation_windows, s.update, s.best_update)
        _require(self.test_coverage_sha256 != self.holdout_coverage_sha256
                 and s.latest_sha256 != s.best_sha256
                 and s.best_update <= s.update <= p.max_updates and s.update % p.cycle_updates == 0
                 and (s.best_update % p.batches_per_epoch == 0 or s.best_update % p.cycle_updates == 0))
        return sha256(b"recent-design-v1\0" + _json(asdict(self))).hexdigest()


@contextmanager
def _verified(blocks, verified, purpose, role, split, design, expected, audited_tails):
    _sha(expected, split)
    _require(purpose == "recent_frozen" and type(role) is str and role in ("test", "holdout")
             and type(design) is RecentDesign and design.digest() == expected
             and type(verified) is VerifiedValidation and split == design.split)
    validation = verified.validation

    def check():
        _require(design.digest() == expected and verified.validation is validation
                 and verified.original_inputs == verified.checkpoint_inputs == design.inputs
                 and verified.validation_digest == design.primary.validation_digest
                 and len(validation) == design.validation_windows
                 and _exact(validation.cfg, Settings())
                 and _scaler(validation.stats) == design.scaler_sha256)
        reverify_validation(validation, design.primary.validation_digest)

    check()
    pins = dict(role=role, split=split, expected_split=design.split,
                expected_content_sha256=design.content_sha256, audited_tails=audited_tails,
                expected_coverage_sha256=getattr(design, role + "_coverage_sha256"),
                frozen=validation.stats.state(), scaler_sha256=design.scaler_sha256)
    rows = verify_recent_coverage(blocks, **pins)
    _require(type(rows) is RecentRows and _exact(rows.cfg, Settings())
             and not rows.augment and not rows.withhold)
    yield rows
    rows.reverify(blocks, **pins)
    check()


def _strict_metadata(snapshot, design):
    # The frozen loader checks hashes, selection and weights. Its configuration
    # equality alone admits e.g. 42.0 for seed=42. Recheck the authenticated
    # metadata, including the embedded best, without allocating model tensors.
    s = design.primary
    for name, pin in (("latest", s.latest_sha256), ("best", s.best_sha256)):
        raw = (Path(snapshot) / (name + ".pt")).read_bytes()
        _require(sha256(raw).hexdigest() == pin)
        state = torch.load(BytesIO(raw), weights_only=True, map_location="meta")
        del raw
        configs = (state,)
        if name == "latest":
            configs = state["config"], state["best"]
            support = {}
            for report in state["history"]:
                _require(type(report["update"]) is int)
                for cohort, counts in report["cohorts"].items():
                    pair = counts["people"], counts["windows"]
                    _require(support.setdefault(cohort, pair) == pair)
        for config in configs:
            _require(type(config["plan"]) is dict
                     and _same(checkpoint_plan(config["plan"]), asdict(design.plan))
                     and _same(config["settings"], asdict(Settings())))


@dataclass(frozen=True, repr=False)
class _Order:
    """Only the length and source slices needed by outer_predict._ordered."""
    data: RecentRows

    def __len__(self):
        return len(self.data)


@torch.inference_mode()
def _predict(model, rows, plan, device):
    with _execution(device):
        _require(_check_model(model, rows, plan, device))
        if not len(rows):
            return None
        if device != "cpu":
            model.to(device)
        predictions = np.empty((len(rows), 24), dtype=np.float32)
        loader = DataLoader(rows, batch_size=32, shuffle=False, generator=torch.Generator())
        for batch, span in _ordered(_Order(rows), loader):
            n = span.stop - span.start
            x = batch["x"]
            _require(n == min(32, len(rows) - span.start) and x.shape == (n, rows.cfg.steps, 3)
                     and x.device.type == "cpu" and x.dtype == torch.float32
                     and x.isfinite().all() and not batch["masked"].any())
            point = forward(model, dict(x=x.to(device), metadata=batch["metadata"]))[1]
            point = _cpu_output(point, (n, 24), device)
            values = point * rows.stats.scale[0] + rows.stats.mean[0]
            _require(values.dtype == torch.float32 and values.isfinite().all())
            predictions[span] = values.numpy()
        predictions.flags.writeable = False
        return predictions


def _receipt(rows, design_sha256, predictions):
    digest = None
    if len(rows):
        _require(type(predictions) is np.ndarray and predictions.shape == (len(rows), 24)
                 and predictions.dtype == np.float32 and not predictions.flags.writeable)
        digest = full_prediction_digest(predictions, expected_inputs=rows.coverage_sha256)
    else:
        _require(predictions is None)
    identity = [design_sha256, rows.partition, rows.coverage_sha256, len(rows), digest]
    return sha256(b"recent-points-v1\0" + _json(identity)).hexdigest()


@dataclass(frozen=True, repr=False)
class _RecentPoints:
    predictions: np.ndarray | None
    prediction_sha256: str


def predict_recent(snapshot, verified, blocks, *, purpose, role, split, design,
                   expected_design_sha256, audited_tails=None, device="cpu"):
    """Predict every eligible origin once, including rows without future labels.

    Pass unfiltered blocks and split from prepare(evaluation=True). Explicit
    device="cuda:0" requires a matching design and one visible GPU. Empty roles
    produce a bound receipt and no prediction array or model forward.
    """
    with _verified(blocks, verified, purpose, role, split, design,
                   expected_design_sha256, audited_tails) as rows:
        _require(type(device) is str and device == design.device)
        s = design.primary
        model = _load_verified_snapshot(
            snapshot, verified.validation, plan=design.plan, package_sha256=s.package_sha256,
            split=split, inputs=design.inputs, train_windows=design.train_windows,
            validation_windows=design.validation_windows, update=s.update, best_update=s.best_update,
            expected=DEVELOPMENT, pins=(s.latest_sha256, s.best_sha256))
        _strict_metadata(snapshot, design)
        values = _predict(model, rows, design.plan, device)
        return _RecentPoints(values, _receipt(rows, expected_design_sha256, values))


def _aggregate(rows, predictions, sources):
    # Reconstruct each measured endpoint directly from the verified sources.
    # Match Windows' float32 labels before subtracting in double precision.
    cadence = {s.cohort: s.record.cadence for s in sources}
    visits = defaultdict(list)
    start = 0
    for visit in rows.series:
        stop = start + len(visit.origins)
        visits[visit.cohort].append((visit, predictions[start:stop]))
        start = stop
    _require(start == len(rows))
    cohorts = {}
    for name in sorted(cadence):
        group = visits[name]
        eligible = dict(people=len({v.record.person for v, _ in group}), visits=len(group),
                        origins=sum(len(v.origins) for v, _ in group))
        horizons = {}
        for step in HORIZONS:
            errors = defaultdict(list)
            for visit, points in group:
                s = visit.source
                ix = nearest(s.times, visit.origins + step * STEP, s.cfg.target_seconds * 1e9)
                keep = ix >= 0
                if keep.any():
                    y = s.values[ix[keep]].astype(np.float32)
                    err = points[keep, step - 1].astype(np.float64) - y
                    _require(np.isfinite(err).all())
                    errors[s.record.person].append((math.fsum(err * err), len(err)))
            scores, targets, measured_visits = [], 0, 0
            for parts in errors.values():
                count = sum(n for _, n in parts)
                scores.append(math.sqrt(math.fsum(e for e, _ in parts) / count))
                targets += count
                measured_visits += len(parts)
            horizons[str(5 * step)] = dict(supported=bool(scores), people=len(scores),
                                           visits=measured_visits, targets=targets,
                                           rmse=math.fsum(scores) / len(scores) if scores else None)
        cohorts[name] = dict(cadence_minutes=cadence[name], eligible=eligible, horizons=horizons)
    return cohorts


def recent_report(points, verified, blocks, *, purpose, role, split, design,
                  expected_design_sha256, expected_prediction_sha256, audited_tails=None):
    """Recount support and mean participant RMSE by cohort and horizon (minutes).

    Eligible counts include all incomplete origins, even in visits with no
    ordinary origins. Horizon counts include measured contributors only. A
    missing estimate is None with supported=False and zero denominators.
    """
    _sha(expected_prediction_sha256)
    with _verified(blocks, verified, purpose, role, split, design,
                   expected_design_sha256, audited_tails) as rows:
        _require(type(points) is _RecentPoints
                 and points.prediction_sha256 == expected_prediction_sha256
                 == _receipt(rows, expected_design_sha256, points.predictions))
        cohorts = _aggregate(rows, points.predictions, blocks[role])
        _require(_receipt(rows, expected_design_sha256, points.predictions) == expected_prediction_sha256)
        return dict(role=role, population="naturally_incomplete_recent_cgm", units="mg/dL",
                    training_seed=design.plan.seed, mode=design.plan.mode,
                    horizons_minutes=[5 * h for h in HORIZONS], origins=len(rows), cohorts=cohorts)
