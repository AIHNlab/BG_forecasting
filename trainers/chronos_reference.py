"""Fixed development-validation sample for a supplied zero-shot Chronos pipeline.

Use validation_sample once, then give the same Windows view to every frozen
comparator. Feed prediction_batches into origin_stats.participant_stats.
History 512 is primary and 6 is a prespecified sensitivity, never a tuning grid.
The caller must verify the source split at load time and supply its observed
digest plus an independent pin. Windows alone cannot reconstruct split identity.
No model loading, fitting, calibration or threshold selection is performed here.
"""
from collections import defaultdict
from copy import copy
from hashlib import sha256
import json
import math
import re

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.partitions import HOLDOUT
from data.windows import HORIZONS, STEP, TrainingStats, Windows, cohort, nearest
from pipeline.native_data import DEVELOPMENT, SOURCES
from trainers.native_run import validation_scenario
from trainers.origin_stats import ValidationRows


def _require(condition):
    if not condition:
        raise ValueError("Invalid frozen Chronos validation input")


def _check(data, *, sampled=False):
    _require(isinstance(data, Windows) and data.partition == "validation"
             and not data.augment and not data.withhold
             and validation_scenario(data) == (("chronos_sample", 42) if sampled else None)
             and data.cfg.stride == 1 and data.cfg.target_seconds < 150)
    for s in data.series:
        _require(s.partition == "validation" and s.cfg == data.cfg
                 and s.record.dataset in SOURCES and s.record.dataset not in HOLDOUT
                 and s.cohort == cohort(s.record.dataset) and s.cohort in DEVELOPMENT)


def _eligible(s):
    # Native target bands are disjoint below half a step. Match measured
    # timestamps directly without using predicted values or event outcomes.
    t = s.origins
    _require(t.ndim == 1 and t.dtype.kind == "i" and np.all(t[1:] > t[:-1]))
    ix = s.times.searchsorted(t)
    _require(np.all(ix < len(s.times)) and np.array_equal(s.times[ix], t)
             and np.isfinite(s.values[ix]).all())
    keep = np.ones(len(t), dtype=bool)
    for h in HORIZONS:
        target = nearest(s.times, t + h * STEP, s.cfg.target_seconds * 1e9)
        keep &= (target >= 0) & np.isfinite(s.values[target])
    return t[keep]


def _support(data):
    return tuple((s.record.key, sha256(s.origins.tobytes()).digest()) for s in data.series)


def validation_sample(validation, *, split, expected_split, expected=DEVELOPMENT,
                      purpose="validation_frozen"):
    """Uniform without replacement over eligible origins pooled across visits.

    Participants without complete targets have no eligible origins. Reject
    loss of a whole requested cohort. Source arrays are shared read-only by
    convention. Selected origin arrays are new and non-writeable.
    """
    _require(purpose == "validation_frozen" and isinstance(split, str)
             and re.fullmatch("[0-9a-f]{64}", split) and split == expected_split)
    _check(validation)
    expected = set(expected)
    _require(not hasattr(validation, "_chronos_support") and expected
             and {s.cohort for s in validation.series} == expected)
    groups = defaultdict(dict)
    for s in validation.series:
        person = (s.cohort, s.record.person)
        visit = (s.record.dataset, s.record.visit)
        _require(visit not in groups[person] and not hasattr(s, "_chronos_sample"))
        groups[person][visit] = s

    parts = []
    for person, visits in sorted(groups.items()):
        ordered = [visits[k] for k in sorted(visits)]
        candidates = [_eligible(s) for s in ordered]
        total = sum(map(len, candidates))
        if not total:
            continue
        key = json.dumps(["chronos-validation-v1", 42, *person], separators=(",", ":")).encode()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(sha256(key).digest(), "big")))
        selected = np.sort(rng.choice(total, min(128, total), replace=False))
        offset = 0
        for source, times in zip(ordered, candidates):
            local = selected[(selected >= offset) & (selected < offset + len(times))] - offset
            offset += len(times)
            if len(local):
                part = copy(source)
                part.origins = times[local]
                part.origins.flags.writeable = False
                part._chronos_sample = True
                parts.append(part)
    _require({s.cohort for s in parts} == expected)
    # Preserve preprocessing values without sharing the training stats object
    # required by native.fit for model/epoch selection on a validation pair.
    frozen = TrainingStats.from_state(validation.stats.state())
    view = Windows(parts, frozen)
    view._chronos_support = _support(view)
    view._chronos_split = split
    for item in (view, *view.series):
        item.scenario = "chronos_sample"
        item.scenario_seed = 42
    return view


@torch.inference_mode()
def _predict(pipeline, batch, stats, history):
    x, mask = batch["x"], batch["masked"]
    _require(type(history) is int and history in (512, 6))
    _require(x.ndim == 3 and x.shape[0] and x.shape[1] >= history and x.shape[2] == 3
             and x.is_floating_point() and mask.shape == x.shape and not mask.any()
             and not (x == -6).any() and not torch.isinf(x).any())
    mean, scale = float(stats.mean[0]), float(stats.scale[0])
    _require(math.isfinite(mean) and math.isfinite(scale) and scale > 0)
    glucose = x[:, -history:, 0]
    missing = (glucose == -9) | torch.isnan(glucose)
    context = glucose.masked_fill(missing, torch.nan) * scale + mean
    _require(torch.isfinite(context[:, -1]).all() and not torch.isinf(context).any())
    samples = pipeline.predict(context, prediction_length=24, num_samples=20,
                               temperature=1.0, top_k=50, top_p=1.0,
                               limit_prediction_length=True)
    _require(isinstance(samples, torch.Tensor) and samples.shape == (len(x), 20, 24)
             and samples.is_floating_point() and torch.isfinite(samples).all())
    return samples.median(dim=1).values.cpu()


def prediction_batches(pipeline, view, *, expected_split, history=512, batch_size=32,
                       purpose="validation_frozen"):
    """Yield frozen native CPU batches and unscaled point forecasts in mg/dL.

    Pass an already frozen pipeline. Chronos sampling RNG is caller-managed;
    the fixed per-participant seed governs origin selection only.
    """
    _check(view, sampled=True)
    _require(purpose == "validation_frozen" and hasattr(view, "_chronos_support")
             and view._chronos_split == expected_split and _support(view) == view._chronos_support
             and all(getattr(s, "_chronos_sample", False) for s in view.series)
             and type(batch_size) is int and batch_size > 0
             and type(history) is int and history in (512, 6) and history <= view.cfg.steps)
    model = getattr(pipeline, "model", pipeline)
    if isinstance(model, torch.nn.Module):
        _require(not any(module.training for module in model.modules()))
    for batch in DataLoader(ValidationRows(view), batch_size=batch_size, shuffle=False):
        yield batch, _predict(pipeline, batch, view.stats, history)
