"""Exact event-input change mask for frozen, unaugmented validation Windows.

Compare native float32 x, optionally only its final history_steps slots. Event
scenarios leave CGM, metadata, labels and origin order unchanged. Padding and
reconstruction fields can change without changing x and are NOT covered.
Require valid native inputs and a verified, immutable source. This helper
neither scores nor selects rows. Always score every origin in original order.
"""
import numpy as np

from data.windows import STEP
from trainers.native_run import validation_scenario
from trainers.validation_perturbations import validation_view


def _near(times, other):
    # Two timestamps can share a right-closed slot only if closer than STEP.
    return (other.searchsorted(times + STEP) >
            other.searchsorted(times - STEP, side="right"))


def _intervals(source, changed, name, steps):
    times, available, _ = source.events[name]
    limits = np.iinfo(np.int64)
    if len(times) and (int(times[0]) < limits.min + STEP or
                       int(times[-1]) > limits.max - steps * STEP):
        raise ValueError("Event interval outside signed nanosecond range")
    stop = times + steps * STEP
    ambiguous = np.zeros(len(times), dtype=bool)
    if name in changed.events:
        retained, later, _ = changed.events[name]
        if name == "carbInput":
            # Delay changes availability, never occurrence or history expiry.
            stop = np.minimum(stop, later)
            # A retained neighbour can hide a change after float32 scaling.
            ambiguous = (times.searchsorted(times + STEP) -
                         times.searchsorted(times - STEP, side="right")) > 1
        else:
            # Native thinning removes all entries at a dropped occurrence.
            dropped = ~np.isin(times, retained)
            times, available, stop = times[dropped], available[dropped], stop[dropped]
            ambiguous = _near(times, retained)
    if name in source.gaps:
        gaps = source.gaps[name]
        ambiguous |= _near(times, gaps)
        # A gap at the exact occurrence always masks its entire slot.
        masked = np.isin(times, gaps)
        stop[masked] = times[masked]
    lo = source.origins.searchsorted(available)
    hi = source.origins.searchsorted(stop)
    return lo, hi, ambiguous


def affected_origins(validation, scenario, *, seed=42, history_steps=None):
    """Return (native scenario view, boolean mask) in original Windows order.

    Default to the full input. Use 72 only for the matching 72-slot LSTM.
    True means some supplied input value changed, not that forecasts differ.
    CGM outages require separate evaluation. Never infer attended positions,
    threshold changes or score eligibility from this mask.
    """
    steps = validation.cfg.steps if history_steps is None else history_steps
    if (type(steps) is not int or not 1 <= steps <= validation.cfg.steps
            or validation_scenario(validation) is not None):
        raise ValueError("Require original validation windows and valid history")
    view = validation_view(validation, scenario, seed=seed)
    if scenario.startswith("cgm_outage_"):
        raise ValueError("Event perturbations only")
    result = np.zeros(len(view), dtype=bool)
    offset = 0
    for source, changed in zip(validation.series, view.series):
        if np.any(source.origins[1:] <= source.origins[:-1]):
            raise ValueError("Expected increasing validation origins")
        n = len(source.origins)
        # Range increments avoid expanding a single event into thousands of rows.
        diff = np.zeros((2, n + 1), dtype=np.int64)
        for name, event in source.events.items():
            if changed.events.get(name) is event:
                continue
            lo, hi, ambiguous = _intervals(source, changed, name, steps)
            use = lo < hi
            kind = ambiguous[use].astype(int)
            np.add.at(diff, (kind, lo[use]), 1)
            np.add.at(diff, (kind, hi[use]), -1)
        certain, possible = diff[:, :-1].cumsum(axis=1) > 0
        result[offset:offset+n] = certain
        # Reuse native binning, padding, gap suppression, and rounding for
        # ambiguous rows without a separately proven change.
        for local in np.flatnonzero(possible & ~certain):
            i = int(offset + local)
            result[i] = not np.array_equal(validation[i]["x"][-steps:], view[i]["x"][-steps:])
        offset += n
    return view, result
