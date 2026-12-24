"""Private point evaluation on immutable, independently verified _OuterRows.

Before use bind the final split, ordered visit/origin and source content manifest,
partition, cohort coverage, settings, scaler, package and selected checkpoint
to the approved plan. Use checkpoint settings (including lstm_windows for LSTM)
and the separately verified training stats.state(). For regression supply the
unchanged load_linear result with its artifact and fitting identity verified.
This module neither authorizes nor loads artifacts. Only report is aggregate.
Keep participants, predictions and heads private and bound to this exact row
order. No threshold selection, alarm metrics or warning scoring here.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from architectures.iTransformerMasked import Model
from architectures.matched_itransformer import MatchedITransformer
from architectures.native_lstm import NativeLSTM
from data.windows import HORIZONS, TrainingStats
from pipeline.native_data import DEVELOPMENT
from trainers.frozen_linear import _check
from trainers.limited_context import DAY
from trainers.linear_batches import glucose_batches
from trainers.native import (Plan, _WithoutDiagnosisTreatment, _check_lstm_windows,
                             check_ablation_weights, forward)
from trainers.native_linear import Linear, _design
from trainers.native_metrics import Metrics
from trainers.outer_forecasts import _OuterRows, _participant_stats


@dataclass(frozen=True, repr=False)
class _Output:
    report: dict
    participants: list
    predictions: np.ndarray | None
    heads: dict | None


def _require(ok):
    if not ok:
        raise ValueError("Invalid frozen outer prediction")


def _validate(rows, batch_size, settings, stats):
    _require(type(rows) is _OuterRows and type(batch_size) is int and batch_size > 0
             and rows.settings == settings and rows.data.cfg == settings
             and rows.data.stats.state() == stats and TrainingStats.from_state(stats).state() == stats)


@contextmanager
def _execution(device):
    """CUDA backend flags are process-wide. Use a dedicated inference process."""
    _require(type(device) is str and device in ("cpu", "cuda:0"))
    with torch.autocast("cpu", enabled=False):
        if device == "cpu":
            yield
            return
        _require(torch.cuda.is_available() and torch.cuda.device_count() == 1)
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,
                                            benchmark=False, deterministic=True, allow_tf32=False), \
                    torch.autocast("cuda", enabled=False):
                _require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32)
                yield
        finally:
            torch.set_float32_matmul_precision(precision)


def _check_timexer_plan(plan):
    _require(type(plan) is Plan and type(plan.architecture) is str and plan.architecture == "timexer"
             and type(plan.mode) is str and plan.mode == "none" and plan.optimize_alarms is False
             and type(plan.ablation) is str and plan.ablation == "none"
             and plan.channel_tokens is True and plan.include_metadata is True
             and type(plan.token_size) is int and plan.token_size > 0 and plan.token_size % 8 == 0
             and type(plan.encoder_layers) is int and plan.encoder_layers > 0)


def _check_timexer(model, data, plan):
    # Preserve the ability to use earlier bundles without the optional module.
    from architectures.timexer import TimeXer

    _check_timexer_plan(plan)
    steps, patch, width = data.cfg.steps, data.cfg.patch, plan.token_size
    _require(type(model) is TimeXer and model.steps == steps)
    enc = model.encoder_model
    _require(enc.patch == patch and enc.d_model == width and enc.n_features == 2
             and enc.include_metadata is True and enc.clinical_support == frozenset(data.stats.support)
             and type(enc.channel_tokens) is torch.nn.Parameter
             and enc.channel_tokens.shape == (2, 1, width)
             and enc.patch_projection.weight.shape == (width, 2 * patch)
             and enc.embed.value_embedding.weight.shape == (width, 2 * steps)
             and len(enc.encoder) == plan.encoder_layers
             and all(layer.self_attention.num_heads == layer.cross_attention.num_heads == 8
                     for layer in enc.encoder)
             and model.forecast_projector[1].weight.shape == (24, width * (steps // patch + 1)))


def _check_model(model, data, plan, device):
    _require(type(plan) is Plan and type(plan.architecture) is str and isinstance(model, torch.nn.Module)
             and not any(m.training for m in model.modules())
             and not any(p.requires_grad for p in model.parameters()))
    tensors = (*model.parameters(), *model.buffers())
    placement = {str(t.device) for t in tensors}
    _require(placement == {"cpu"} or placement == {device})
    for t in tensors:
        _require(not t.is_floating_point() or (t.dtype == torch.float32 and t.isfinite().all()))
    if plan.architecture == "lstm":
        _check_lstm_windows(data)
        _require(type(model) is NativeLSTM and model.history_steps == 72)
        return False
    _require(data.cfg.mask_probability > 0)
    if plan.architecture == "timexer":
        _check_timexer(model, data, plan)
        return False
    if plan.architecture == "matched":
        _require(type(model) is MatchedITransformer and model.steps == data.cfg.steps)
    else:
        _require(plan.architecture == "native")
        cls = _WithoutDiagnosisTreatment if plan.ablation == "no_diagnosis_treatment" else Model
        _require(type(model) is cls and model.seq_len == data.cfg.patch and not model.use_norm
                 and not model.gaussian_forecast
                 and getattr(model, "no_recorded_events", False) is (plan.ablation == "no_recorded_events")
                 and model.optimize_alarms is plan.optimize_alarms
                 and model.reconstruction == (plan.mode != "none")
                 and model.history_limit == (DAY if plan.ablation == "context_1d" else None))
        check_ablation_weights(plan, model.state_dict())
    enc = model.encoder_model
    _require(enc.clinical_support == frozenset(data.stats.support)
             and enc.include_metadata == (plan.include_metadata and plan.ablation != "no_metadata")
             and (enc.channel_tokens is not None) == plan.channel_tokens
             and enc.d_model == plan.token_size and len(enc.encoder.attn_layers) == plan.encoder_layers)
    return plan.architecture == "native" and plan.optimize_alarms


def _ordered(rows, batches):
    """Check contiguous source slices even across a batch spanning two visits."""
    offset = 0
    for batch in batches:
        origins = batch["origin"]
        n = len(origins)
        _require(n and offset + n <= len(rows) and origins.shape == (n,))
        i = 0
        while i < n:
            k = rows.data.ends.searchsorted(offset, side="right")
            s = rows.data.series[k]
            start = offset - (int(rows.data.ends[k-1]) if k else 0)
            size = min(n-i, len(s.origins)-start)
            _require(size > 0 and np.array_equal(origins[i:i+size].numpy(), s.origins[start:start+size]))
            for field, value in zip(("dataset", "person", "visit", "cohort"), (*s.record.key, s.cohort)):
                _require(list(batch[field][i:i+size]) == [value]*size)
            i += size
            offset += size
        yield batch, slice(offset-n, offset)
    _require(offset == len(rows))


def _evaluate(rows, pairs, predictions=None, heads=None):
    metrics = Metrics()

    def stream():
        for batch, values in pairs:
            yield batch, values  # _participant_stats verifies native truth before resuming.
            metrics.add(batch, values)

    participants = _participant_stats(rows, stream())
    if predictions is not None:
        predictions.flags.writeable = False
    for array in (heads or {}).values():
        array.flags.writeable = False
    return _Output(metrics.report(rows.cohorts), participants, predictions, heads)


@torch.inference_mode()
def _predict_outer(model, rows, *, plan, settings, stats, batch_size=32, retain=False, device="cpu"):
    """One pass. Optional [N,24] mg/dL and trained high/low [N] probabilities.

    Only explicit device="cuda:0" enables CUDA and requires one visible GPU.
    Use a frozen CPU model (a temporary copy moves) or one already on cuda:0.
    The original model and ordered CPU batches stay on their original devices.
    """
    _validate(rows, batch_size, settings, stats)
    _require(type(retain) is bool)
    with _execution(device):
        trained = _check_model(model, rows.data, plan, device)
        if str(next(model.parameters()).device) != device:
            model = deepcopy(model).to(device)
        return _neural_pass(model, rows, settings, batch_size, retain, trained, device)


def _cpu_output(tensor, shape, device):
    _require(isinstance(tensor, torch.Tensor) and tensor.shape == shape
             and tensor.dtype == torch.float32 and str(tensor.device) == device)
    value = tensor.detach().cpu()
    _require(value.isfinite().all())
    return value


def _neural_pass(model, rows, settings, batch_size, retain, trained, device):
    predictions = np.empty((len(rows), 24), dtype="f") if retain else None
    heads = {k: np.empty(len(rows)) for k in ("low", "high")} if trained and retain else None

    def pairs():
        loader = DataLoader(rows, batch_size=batch_size, shuffle=False, generator=torch.Generator())
        for batch, span in _ordered(rows, loader):
            n = len(batch["origin"])
            _require(batch["x"].shape == (n, settings.steps, 3) and batch["x"].isfinite().all()
                     and not batch["masked"].any())
            # Both encoders cast numeric metadata to the embedding device.
            # visible_history moves its interpolation boundary slice as needed.
            _require(batch["x"].dtype == torch.float32 and batch["x"].device.type == "cpu")
            inputs = dict(batch, x=batch["x"].to(device))
            point, high, low = forward(model, inputs)[1:]
            point = _cpu_output(point, (n, 24), device)
            values = point * rows.data.stats.scale[0] + rows.data.stats.mean[0]
            _require(values.dtype == torch.float32 and values.isfinite().all())
            if trained:
                for label, z in (("high", high), ("low", low)):
                    z = _cpu_output(z, (n, 1), device)
                    if heads is not None:
                        heads[label][span] = z.double().sigmoid().flatten().numpy()
            if retain:
                predictions[span] = values.numpy()
            del inputs, high, low
            yield batch, values

    return _evaluate(rows, pairs(), predictions, heads)


@torch.inference_mode()
def _predict_linear(model, rows, *, source, batch_size=4096, retain=False):
    """Optionally retain ordered 30/60/120-minute mg/dL points from this pass."""
    _require(type(retain) is bool and type(model) is Linear and source in ("global", "local", "persistence"))
    _validate(rows, batch_size, model.cfg, model.stats)
    names = set(model.weights) - {"global"}
    _require(names and names <= DEVELOPMENT and model.cfg.steps >= 25
             and all(not matrix.flags.writeable for matrix in model.weights.values()))
    _check(model.weights, names)
    if source == "local":
        _require(rows.partition == "test" and rows.cohorts <= names)
    columns = np.array(HORIZONS) - 1

    dtype = np.float32 if source == "persistence" else np.float64
    predictions = np.empty((len(rows), 3), dtype=dtype) if retain else None

    def pairs():
        batches = glucose_batches(rows.data, batch_size, with_origins=True)
        for batch, span in _ordered(rows, batches):
            x = batch["x"][:, -1, 0]
            _require(batch["x"].isfinite().all() and not ((x == -9) | (x == -6)).any())
            if source == "persistence":
                y = x * rows.data.stats.scale[0] + rows.data.stats.mean[0]
                pred = y[:, None].expand(-1, 24)
            else:
                # Preserve the original full matrix product and its rounding.
                # A 15-minute local fit may lack intermediate columns. Only
                # those structurally unsupported slots may contain NaNs.
                key = "global" if source == "global" else batch["cohort"][0]
                if source == "local":
                    _require(all(c == key for c in batch["cohort"]))
                design, _ = _design(batch)
                matrix = model.weights[key]
                values = design @ matrix
                _require(np.isfinite(values[:, np.isfinite(matrix[0])]).all())
                pred = torch.from_numpy(values)
            _require(pred[:, columns].isfinite().all())
            if retain:
                _require(pred.numpy().dtype == dtype)
                predictions[span] = pred.numpy()[:, columns]
            yield batch, pred

    if retain:
        return _evaluate(rows, pairs(), predictions)
    return _evaluate(rows, pairs())
