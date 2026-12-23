"""Single-scenario, unaugmented validation views for frozen models.

Use validation_view(windows, scenario, seed=42) and read batches via Windows
indexing or DataLoader. Linear.evaluate also follows this path. Use
input_digest(view) separately from the unmodified training pair digest.
Views share unchanged arrays, records and training statistics as read-only
inputs. Never use these views to fit, tune, or recompute origin eligibility.

CGM outages are secondary stress tests conditional on original eligibility.
Remove actual readings in [origin - duration, origin) before native matching
and interpolation. A jittered reading outside this interval may still match
the boundary slot. A removed interpolation endpoint can also affect preceding
slots. Targets always come from the complete original measurement series.
"""
from copy import copy
from hashlib import blake2b
import json

import numpy as np

from data.partitions import HOLDOUT
from data.windows import Series, STEP, Windows


_REMOVE = {"no_bolus": ("bolus",), "no_meals": ("carbInput",),
           "no_events": ("bolus", "carbInput")}
SCENARIOS = frozenset((*_REMOVE, "meal_delay_30", "meal_delay_60",
                       "bolus_thin_25", "bolus_thin_50", "cgm_outage_30", "cgm_outage_60"))


class _OutageSeries(Series):
    def __init__(self, source, duration):
        # Do not call Series.__init__: it would recompute eligibility.
        self.__dict__.update(vars(source))
        self.duration = duration

    def inputs(self, origin, hidden):
        # Bound per-sample work to the window plus one slot for jitter.
        lo, hi, at = self.times.searchsorted(
            [origin - self.cfg.steps * STEP, origin - self.duration, origin])
        if at == len(self.times) or self.times[at] != origin:
            raise ValueError("Expected a measured origin")
        local = copy(self)
        local.times = np.concatenate((self.times[lo:hi], self.times[at:at+1]))
        local.values = np.concatenate((self.values[lo:hi], self.values[at:at+1]))
        return Series.inputs(local, origin, hidden)


def _thin(record, event, scenario, seed):
    # Independent Bernoulli draws per unique occurrence, never per origin or
    # row. Hashing the timestamp avoids shifting draws when rows are added.
    times, _, _ = event
    unique, inverse = np.unique(times, return_inverse=True)
    prefix = json.dumps([seed, "bolus_thin", record.key], separators=(",", ":")).encode()
    base = blake2b(prefix, digest_size=8)
    cutoff = (1 << 62) if scenario == "bolus_thin_25" else (1 << 63)

    def retain(t):
        draw = base.copy()
        draw.update(int(t).to_bytes(8, "big", signed=True))
        return int.from_bytes(draw.digest(), "big") >= cutoff

    keep = np.fromiter(map(retain, unique), dtype=bool, count=len(unique))[inverse]
    return tuple(values[keep] for values in event)


def _perturb(source, scenario, seed):
    if scenario.startswith("cgm_outage_"):
        return _OutageSeries(source, int(scenario[-2:]) * (STEP // 5))

    s = copy(source)
    s.events = source.events.copy()
    if scenario in _REMOVE:
        for name in _REMOVE[scenario]:
            s.events.pop(name, None)
    elif scenario.startswith("meal_delay_") and "carbInput" in s.events:
        times, available, values = s.events["carbInput"]
        delay = int(scenario[-2:]) * (STEP // 5)
        if np.any(available > np.iinfo(np.int64).max - delay):
            raise ValueError("Meal delay exceeds timestamp range")
        s.events["carbInput"] = (times, available + delay, values)
    elif scenario.startswith("bolus_thin_") and "bolus" in s.events:
        s.events["bolus"] = _thin(s.record, s.events["bolus"], scenario, seed)

    # Rebuild Series' causal padding index without looking at future events.
    first = s.times[0]
    early = []
    for times, available, _ in s.events.values():
        n = times.searchsorted(first)
        early.extend(zip(available[:n], times[:n]))
    early.sort()
    s.starts = np.array([a for a, _ in early], dtype=np.int64)
    s.start = np.minimum.accumulate([first] + [t for _, t in early])
    return s


def validation_view(windows, scenario, *, seed=42):
    """Return one fresh Windows view for a name in SCENARIOS.

    Meal delays add minutes to actual availability without moving occurrence.
    Bolus rates are drop probabilities, not fixed quotas. The seed,
    recording key and occurrence nanoseconds determine each draw. Use the
    same underlying draws for both rates so that the removed sets nest. Use the
    same identity/time namespace for comparisons. Removal affects inputs and
    history reconstruction fields only, never future CGM labels or offsets.
    """
    if not isinstance(scenario, str) or scenario not in SCENARIOS or type(seed) is not int:
        raise ValueError("Expected a supported scenario and integer seed")
    if (not isinstance(windows, Windows) or windows.partition != "validation"
            or windows.augment or windows.withhold or hasattr(windows, "scenario")
            or any(hasattr(s, "scenario") or s.partition != "validation"
                   or s.record.dataset in HOLDOUT or s.cohort in HOLDOUT
                   or s.cfg != windows.cfg for s in windows.series)):
        raise ValueError("Expected unmodified validation windows")
    view = Windows([_perturb(s, scenario, seed) for s in windows.series], windows.stats)
    # Retain markers on the copied series too, so rewrapping cannot silently
    # bypass the outage guard or erase the scenario from a replay digest.
    for item in (view, *view.series):
        item.scenario = scenario
        item.scenario_seed = seed
    return view
