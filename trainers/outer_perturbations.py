"""Private, frozen point-forecast contrasts only. No tuning or alarm selection.

The caller authenticates the split, visits, settings and training scaler
separately, pins the ORIGINAL ordered input digest independently, and keeps
the source immutable throughout iteration. Never log batches or identifiers.
"""
from dataclasses import dataclass

import torch
from torch.utils.data import default_collate

from data.windows import Windows
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows, _require
from trainers.validation_perturbations import SCENARIOS, _perturb


@dataclass(frozen=True, repr=False)
class PointBatch:
    partition: str
    scenario: str
    span: slice
    batch: dict
    changed: torch.Tensor


def perturbation_batches(rows, scenario, *, expected_inputs, batch_size=32):
    """Yield every original index once, including unchanged and partial rows.

    span indexes the full ordered partition. changed compares all channels
    after native scaling and sentinel handling, before model-specific masking.
    It does not indicate a prediction change or define a scoring subset.
    """
    _require(type(rows) is _OuterRows and type(scenario) is str and scenario in SCENARIOS
             and type(batch_size) is int and batch_size > 0
             and type(expected_inputs) is str and len(expected_inputs) == 64)
    rows._check()
    data = rows.data
    _require(input_digest(data) == expected_inputs)

    # Reuse only the pure copy transform. Never construct a new eligibility
    # list, change partition labels or expose a Windows object for fitting.
    view = Windows([_perturb(s, scenario, 42) for s in data.series], data.stats)
    _require(view.partition == rows.partition and len(view.series) == len(data.series))
    for source, altered in zip(data.series, view.series):
        _require(altered is not source and altered.record is source.record
                 and altered.origins is source.origins and altered.times is source.times
                 and altered.values is source.values)

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        samples = []
        for i in range(start, end):
            original, disturbed = rows[i], view[i]
            _require(all(original[k] == disturbed[k] for k in ("origin", "cohort", "person", "visit")))
            sample = {k: original[k] for k in ("dataset", "cohort", "person", "visit", "origin",
                                                "metadata", "future", "offsets")}
            sample.update({k: disturbed[k] for k in ("x", "masked", "padding", "observed",
                                                     "interpolated")})
            samples.append(dict(sample, original_x=original["x"]))
        batch = default_collate(samples)
        x, base = batch["x"], batch.pop("original_x")
        _require(x.shape == base.shape == (end - start, rows.settings.steps, 3)
                 and x.dtype == base.dtype == torch.float32 and not batch["masked"].any()
                 and x.isfinite().all() and base.isfinite().all())
        yield PointBatch(rows.partition, scenario, slice(start, end), batch,
                         (x != base).flatten(1).any(dim=1))
