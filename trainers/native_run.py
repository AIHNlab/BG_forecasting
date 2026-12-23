"""Single-device run state, checkpoint I/O and decisions at complete cosine cycles."""
from dataclasses import dataclass
from hashlib import sha256
import math
import random
import sys

import numpy as np
import torch


@dataclass
class Selection:
    """Select on every validation. Test progress only at a full cycle end."""
    best: float = math.inf
    best_update: int = 0
    cycle_best: float = math.inf
    reference: float = math.inf
    completed: int = 0
    stale: int = 0
    stopped: bool = False

    def observe(self, score, update, *, cycle_end, patience, min_delta):
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        improved = score < self.best
        if improved:
            self.best, self.best_update = score, update
        self.cycle_best = min(self.cycle_best, score)
        if cycle_end:
            self.completed += 1
            if self.cycle_best < self.reference and self.cycle_best <= self.reference - min_delta:
                self.reference = self.cycle_best
                self.stale = 0
            else:
                self.stale += 1
            self.cycle_best = math.inf
            self.stopped = (patience is not None and self.completed >= 2
                            and self.stale >= patience)
        return improved


def validation_scenario(data):
    """Return the provenance tag or reject partially marked or repurposed views."""
    def tag(item):
        if hasattr(item, "scenario") or hasattr(item, "scenario_seed"):
            if not hasattr(item, "scenario") or not hasattr(item, "scenario_seed"):
                raise ValueError("Incomplete validation scenario")
            return item.scenario, item.scenario_seed
        return None

    key = tag(data)
    if any(tag(s) != key for s in data.series):
        raise ValueError("Inconsistent validation scenario")
    sampled = hasattr(data, "_chronos_support") or hasattr(data, "_chronos_split") or any(
        hasattr(s, "_chronos_sample") for s in data.series)
    if sampled or (key is not None and key[0] == "chronos_sample"):
        from trainers.chronos_reference import _support
        from data.partitions import HOLDOUT
        if (key != ("chronos_sample", 42) or data.partition != "validation" or data.augment
                or data.withhold or not hasattr(data, "_chronos_split")
                or any(s.partition != "validation" or s.record.dataset in HOLDOUT or
                       not getattr(s, "_chronos_sample", False) for s in data.series)
                or _support(data) != getattr(data, "_chronos_support", None)):
            raise ValueError("Incomplete or repurposed frozen validation sample")
        return key
    if key is not None:
        from data.partitions import HOLDOUT
        from trainers.validation_perturbations import SCENARIOS
        if (key[0] not in SCENARIOS or type(key[1]) is not int or
                data.partition != "validation" or data.augment or data.withhold or
                any(s.partition != "validation" or s.record.dataset in HOLDOUT or
                    s.cohort in HOLDOUT for s in data.series)):
            raise ValueError("Expected a development validation scenario")
    return key


def input_digest(*datasets):
    """Bind ordered inputs. Digest evaluation views separately from fit pairs."""
    digest = sha256()
    def add(value):
        if isinstance(value, np.ndarray):
            digest.update(repr((value.shape, value.dtype.str)).encode())
            digest.update(np.ascontiguousarray(value).view(np.uint8))
        else:
            digest.update(repr(value).encode())
        digest.update(b"\0")
    # Both fresh and resumed native fits request a train/validation digest.
    # Check provenance before hashing any potentially large training arrays.
    scenarios = [validation_scenario(d) for d in datasets]
    if any(scenarios) and any(d.partition == "train" for d in datasets):
        raise ValueError("Perturbed validation cannot be used for fitting")
    for dataset, scenario in zip(datasets, scenarios):
        add(dataset.partition)
        if scenario is not None:
            if scenario[0] == "chronos_sample":
                add(("validation-subsample-v1", *scenario, dataset._chronos_split))
            else:
                add(("validation-perturbation-v1", *scenario))
        for series in dataset.series:
            add(series.record.key)
            add(series.record.clinical)
            add(str(series.tz))
            for array in (series.times, series.values, series.origins):
                add(array)
            for name, columns in sorted(series.events.items()):
                add(name)
                for array in columns:
                    add(array)
            for name, array in sorted(series.gaps.items()):
                add(name)
                add(array)
    return digest.hexdigest()


def random_state(device='cpu'):
    # NumPy arrays are encoded as primitives for weights_only=True.
    kind, keys, pos, gaussian, cached = np.random.get_state()
    return dict(torch=torch.get_rng_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state(device) if device == "cuda:0" else None,
                numpy=(kind, keys.tolist(), pos, gaussian, cached))


def restore_random(state):
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], "cuda:0")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def peak_rss_mib():
    if not sys.platform.startswith("linux"):
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def atomic_save(path, state):
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)
