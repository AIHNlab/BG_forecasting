"""Development-only timing helper. No CLI, data discovery or submission."""
from copy import copy
import json
from pathlib import Path
import tempfile

import numpy as np

from data.windows import Windows, Settings
from pipeline.native_data import DEVELOPMENT
from trainers.native_pilot import benchmark


def timing_validation(validation, *, per_visit=16, seed=42):
    """Bound timing cost and include each eligible validation recording."""
    if validation.partition != "validation" or validation.augment or validation.withhold:
        raise ValueError("Expected unmodified development validation data")
    if type(per_visit) is not int or per_visit < 1:
        raise ValueError("Positive validation sample size required")
    rng = np.random.default_rng(seed)
    parts = []
    for series in validation.series:
        part = copy(series)
        n = min(len(series.origins), per_visit)
        part.origins = np.sort(rng.choice(series.origins, size=n, replace=False))
        parts.append(part)
    return Windows(parts, validation.stats)


def development_timing(data, digest, private_directory):
    """Consume approved, prepared development inputs and return timing only."""
    if set(data) != {"train", "validation"} or not digest:
        raise ValueError("Require exactly training and validation plus a split digest")
    train, validation = data["train"], data["validation"]
    if train.cfg != Settings() or train.stats is not validation.stats:
        raise ValueError("Expected the frozen pilot settings and shared statistics")
    sample = timing_validation(validation)
    print(json.dumps(dict(all_validation_origins=len(validation),
                          timed_validation_origins=len(sample),
                          validation_visits=len(sample.series))), flush=True)
    with tempfile.TemporaryDirectory(dir=Path(private_directory), prefix="timing-") as tmp:
        return benchmark(train, sample, DEVELOPMENT, digest, Path(tmp),
                         block=100, replay=False)
