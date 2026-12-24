"""Single-pass validation of a frozen model in the development namespace.

Returned forecasts, participant statistics and visits are sensitive. Do not log them or
use perturbed inputs for calibration. Pass only aggregate summaries downstream.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from architectures.native_lstm import NativeLSTM
from data.windows import Series, Windows
from pipeline.native_data import DEVELOPMENT
from trainers.native import forward, on_device, _check_lstm_windows
from trainers.native_metrics import Metrics
from trainers.native_run import validation_scenario
from trainers.origin_stats import ValidationRows, participant_stats
from trainers.outer_predict import _ordered
from trainers.validation_threshold import Visit
from trainers.event_sweep import select_threshold
from trainers.native_events import evaluate_events
from trainers.verified_validation import _validation_digest, reverify_validation


PRIMARY = frozenset({"Ohio", "Tidepool_HCL150", "Tidepool_SAP100",
                     "Glucobench_Weinstock", "T1DEXI"})
GRID = tuple(i / 100 for i in range(101))


@dataclass(repr=False, frozen=True)
class ValidationOutput:
    report: dict
    participants: list
    visits: dict
    scenario: str | None
    predictions: np.ndarray | None = None
    # Only a clean inference pass can bind inputs and scores. In particular,
    # dataclasses.replace must not copy this provenance onto edited visits.
    _input_digest: str | None = field(default=None, init=False, compare=False)
    _head_digest: str | None = field(default=None, init=False, compare=False)


def _check_origins(data):
    # Timing samples are unmarked and can contain every participant. Rebuild
    # eligibility independently of the submitted origin vectors, at stride one.
    if (type(data) is not Windows or data.cfg.stride != 1
            or not np.array_equal(data.ends, np.cumsum([len(s.origins) for s in data.series]))
            or any(type(s) is not Series or s.cfg != data.cfg or not len(s.origins)
                   or not np.array_equal(s.origins, s._origins()) for s in data.series)):
        raise ValueError("Alarms require complete stride-one validation origins")


def _head_digest(visits, inputs):
    """Bind both ordered heads to this pass, including the mutable arrays."""
    digest = sha256(b"validation-heads-v1\0")
    digest.update((inputs or "").encode())
    for direction in ("low", "high"):
        rows = visits.get(("head", direction))
        if type(rows) is not list:
            raise ValueError("Missing validation head")
        digest.update(len(rows).to_bytes(8, "big"))
        for group, v in rows:
            if type(v) is not Visit:
                raise ValueError("Invalid validation visit")
            key = (group, v.partition, v.cohort, v.person, v.visit, v.cadence_minutes, v.scenario)
            digest.update(json.dumps(key, separators=(",", ":")).encode())
            for a in (v.times_ns, v.glucose, v.scores):
                if type(a) is not np.ndarray or a.ndim != 1 or a.dtype.kind not in "if":
                    raise ValueError("Invalid validation vector")
                digest.update(a.dtype.str.encode())
                digest.update(len(a).to_bytes(8, "big"))
                digest.update(np.ascontiguousarray(a).view(np.uint8))
    return digest.hexdigest()


def _group(series):
    clinical = series.record.clinical
    start = pd.Timestamp(series.origins[0], tz=series.tz)
    end = pd.Timestamp(series.origins[-1], tz=series.tz)
    tokens = clinical.tokens(start)
    if tokens != clinical.tokens(end):
        raise ValueError("Changing clinical fields need an explicit subgroup rule")
    diagnosis = tokens["diagnosis_type"]
    if diagnosis != "type2":
        return diagnosis
    treatment = tokens["insulin_treatment"]
    if treatment == "unknown_insulin_treatment":
        return "type2_unknown"
    return "type2_noninsulin" if treatment == "no_insulin" else "type2_insulin"


def forecast_flags(predictions, cadence, *, allow_late_confirmation=False):
    """Binary warnings in the next hour. Input is native forecast in mg/dL."""
    if cadence not in (5, 15):
        raise ValueError("Unknown native interval")
    values = np.asarray(predictions)
    if values.ndim != 2 or values.shape[1] != 24 or not np.isfinite(values).all():
        raise ValueError("Expected complete 24-slot point predictions")
    stride = cadence // 5
    if type(allow_late_confirmation) is not bool:
        raise ValueError("Expected a boolean confirmation option")
    n = 3 if stride == 1 else 2
    # The sensitivity accepts onset through +60 and uses only forecast
    # values for confirmation through +70 (5 min) or +75 (15 min).
    stop = 12 + (n-1) * stride if allow_late_confirmation else 12
    future = values[:, stride-1:stop:stride]
    runs = np.lib.stride_tricks.sliding_window_view(future, n, axis=1)
    return {"high": (runs > 180).all(-1).any(1), "low": (runs < 70).all(-1).any(1)}


def _visits(data, predictions, heads, *, include_confirmation=False):
    result = {}
    offset = 0
    for s in data.series:
        group = _group(s)
        cadence = s.record.cadence
        recording = json.dumps([s.record.dataset, s.record.visit], separators=(",", ":"))
        ix = s.times.searchsorted(s.origins)
        if (np.any(ix >= len(s.times)) or not np.array_equal(s.times[ix], s.origins)
                or np.any(np.diff(ix) <= 0)):
            raise ValueError("Predictions need unique measured origins")
        segment = slice(offset, offset + len(ix))
        offset += len(ix)
        choices = {"forecast": forecast_flags(predictions[segment], cadence)}
        if include_confirmation:
            choices["forecast_with_confirmation"] = forecast_flags(
                predictions[segment], cadence, allow_late_confirmation=True)
        if heads is not None:
            choices["head"] = {k: v[segment] for k, v in heads.items()}
        for source, directions in choices.items():
            for direction, values in directions.items():
                scores = np.full(len(s.times), np.nan)
                scores[ix] = values
                # A warning must precede the threshold crossing. Do not use
                # later confirmation to decide whether to issue now.
                already_beyond = s.values < 70 if direction == "low" else s.values > 180
                scores[already_beyond] = np.nan
                scores.flags.writeable = False
                row = Visit(s.partition, s.cohort, s.record.person, recording,
                            s.times, s.values, scores, cadence, scenario=getattr(data, "scenario", None))
                result.setdefault((source, direction), []).append((group, row))
    if offset != len(predictions):
        raise ValueError("Incomplete visit coverage")
    return result


@torch.inference_mode()
def predict_validation(model, data, *, expected, batch_size=32, alarms=True,
                       include_confirmation=False, retain=False):
    """Use a verified frozen model and deterministic order. No test partition."""
    scenario = validation_scenario(data)  # Reject rewrapped or partially marked views.
    if type(retain) is not bool or (retain and scenario is not None):
        raise ValueError("Retain only complete original validation forecasts")
    if scenario is not None and scenario[0] == "chronos_sample" and alarms:
        raise ValueError("The sampled forecast comparison cannot be used for alarms")
    if type(include_confirmation) is not bool or (include_confirmation and not alarms):
        raise ValueError("Confirmation comparison requires alarms")
    dataset = ValidationRows(data)
    if (any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()) or
            data.withhold or {s.cohort for s in data.series} != set(expected)):
        raise ValueError("Require a frozen model, explicit views and fixed coverage")
    if isinstance(model, NativeLSTM):
        _check_lstm_windows(data)
    trained = getattr(model, "optimize_alarms", False)
    clean_heads = alarms and trained and scenario is None
    inputs = None
    if clean_heads:
        _check_origins(data)
        # Smaller cohorts support comparisons, but only the full development
        # population can supply an independently verifiable policy input pin.
        if {s.cohort for s in data.series} == DEVELOPMENT:
            inputs = _validation_digest(data)
    metrics = Metrics()
    device = str(next(model.parameters()).device)
    predictions = np.empty((len(data), 24), dtype=np.float32) if (alarms or retain) else None
    heads = ({d: np.empty(len(data)) for d in ("high", "low")} if trained and alarms else None)

    def batches():
        # Even sequential DataLoader iterators draw a base seed.
        generator = torch.Generator(device="cpu").manual_seed(42)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, generator=generator)
        # Participant statistics can reorder rows by origin. Retained forecasts
        # and alarm heads must follow the visit order even without future labels.
        for cpu, span in _ordered(dataset, loader):
            batch = on_device(cpu, device)
            _, forecast, high, low = forward(model, batch)
            values = (forecast * data.stats.scale[0] + data.stats.mean[0]).cpu()
            n = span.stop - span.start
            if values.shape != (n, 24) or not torch.isfinite(values).all():
                raise ValueError("Invalid point forecast")
            logits = None
            if trained:
                logits = (high, low)
                for label, z in zip(("high", "low"), logits):
                    if z is None or z.shape != (n, 1) or not torch.isfinite(z).all():
                        raise ValueError("Invalid alarm output")
                    if heads is not None:
                        heads[label][span] = z.detach().cpu().double().sigmoid().flatten().numpy()
            if predictions is not None:
                predictions[span] = values.numpy()
            metrics.add(batch, values.to(device), logits=logits)
            yield cpu, values

    stats = participant_stats(data, batches())
    alarms_by_source = (_visits(data, predictions, heads, include_confirmation=include_confirmation)
                        if alarms else {})
    if retain:
        predictions.flags.writeable = False
    output = ValidationOutput(metrics.report(expected), stats, alarms_by_source,
                              getattr(data, "scenario", None), predictions if retain else None)
    if clean_heads:
        if inputs is not None:
            reverify_validation(data, inputs)
        object.__setattr__(output, "_input_digest", inputs)
        object.__setattr__(output, "_head_digest", _head_digest(output.visits, inputs))
    return output


def calibrate(output, direction, *, budget=.5):
    """Fit one direction on the unperturbed primary validation population only."""
    if (type(output) is not ValidationOutput or output.scenario is not None
            or type(budget) is bool or budget not in (.25, .5, 1.)
            or direction not in ("low", "high") or not output._head_digest
            or output._head_digest != _head_digest(output.visits, output._input_digest)):
        raise ValueError("Need unperturbed validation and trained scores")
    rows = [v for group, v in output.visits["head", direction]
            if v.cadence_minutes == 5 and group in ("type1", "type2_insulin")]
    return select_threshold(rows, direction=direction, thresholds=GRID,
                            false_alerts_per_day=budget, expected_cohorts=PRIMARY)


def score_visits(output, *, source, direction, groups, cadence, cutoff=None,
                 strict=False, sensitivity=False):
    """Yield private recording-key/EventResult pairs. None disables direct warnings."""
    if (source not in ("head", "forecast", "forecast_with_confirmation") or (source, direction) not in output.visits
            or (source != "head" and cutoff is not None) or isinstance(groups, str)
            or cadence not in (5, 15) or type(cutoff) is bool or (cutoff is not None and cutoff not in GRID)):
        raise ValueError("Invalid source, population, or cutoff")
    allowed = set(groups)
    used = 0
    for group, row in output.visits[source, direction]:
        if group not in allowed or row.cadence_minutes != cadence:
            continue
        if row.partition != "validation":
            raise ValueError("Validation only")
        p = row.scores
        threshold = 1.0 if cutoff is None else cutoff
        if source == "head" and cutoff is None:
            p = np.where(np.isfinite(p), 0., np.nan)
        event = evaluate_events(row.times_ns, row.glucose, p, direction=direction,
                                threshold=threshold, cadence_minutes=cadence,
                                strict=strict, sensitivity=sensitivity)
        used += 1
        yield (row.cohort, row.person, row.visit), event
    if not used:
        raise ValueError("No supported visits")
