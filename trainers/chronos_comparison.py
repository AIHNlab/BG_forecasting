"""Secondary frozen-model comparison on common, fully observed horizons.

Only after the study freeze. The caller owns the original source verification,
the signed-off environment, immutable prediction receipts and trajectory model.
This module performs no inference, loading, thresholding or significance tests.
"""
from collections import defaultdict
from dataclasses import dataclass
import json
from hashlib import sha256
import math
import struct

import numpy as np

from data.windows import STEP, nearest
from trainers.chronos_receipt import FrozenChronos, MODEL_REVISION, WEIGHTS_SHA256
from trainers.forecast_family import SETTINGS
from trainers.origin_stats import _text
from trainers.outer_chronos import outer_sample
from trainers.paired_rmse import HORIZONS, ParticipantStats, absolute, compare
from trainers.verified_forecasts import FamilyDesign, _NEURAL, _sha, _validate


def _require(ok):
    if not ok:
        raise ValueError("Invalid sampled forecast comparison")


def _references(rows, sample):
    # Recover native outcomes directly from the fixed source, with complete
    # support required at all three horizons. Retain original window offsets.
    binding = sample.binding
    by_visit = defaultdict(list)
    ends = rows.data.ends
    for j, i in enumerate(sample.indices):
        visit = int(ends.searchsorted(i, side="right"))
        start = int(ends[visit - 1]) if visit else 0
        by_visit[visit].append((j, i - start))
    _require(len(set(sample.indices)) == len(sample.indices))
    target = np.full((len(sample.indices), 3), np.nan)
    groups = defaultdict(list)
    for visit, pairs in by_visit.items():
        s = rows.data.series[visit]
        positions, local = np.asarray(pairs, dtype="i8").T
        origins = s.origins[local]
        _require((np.diff(origins) > 0).all())
        stamp = origins[:, None] + (np.asarray(HORIZONS) // 5) * STEP
        ix = nearest(s.times, stamp, s.cfg.target_seconds * 1e9)
        _require((ix >= 0).all())
        target[positions] = s.values[ix].astype(np.float32)
        groups[s.cohort, s.record.person].append((s, positions, origins, ix))
    _require(np.isfinite(target).all() and len(groups) == sample.eligible_people)
    support = []
    for (cohort, person), visits in sorted(groups.items()):
        visits.sort(key=lambda x: (x[0].record.dataset, x[0].record.visit))
        indices = np.concatenate([v[1] for v in visits])
        _require(0 < len(indices) <= 128)
        for j, h in enumerate(HORIZONS):
            key = sha256(b"chronos-shared-outcome-v1\0")
            for field in (binding, cohort, person):
                _text(key, field)
            key.update(struct.pack(">I", h))
            for s, _, origins, ix in visits:
                _text(key, s.record.dataset)
                _text(key, s.record.visit)
                key.update(struct.pack(">Q", len(origins)))
                key.update(origins.astype(">i8").tobytes())
                key.update(s.times[ix[:, j]].astype(">i8").tobytes())
                key.update(s.values[ix[:, j]].astype(">f8").tobytes())
            support.append((cohort, person, j, indices, key.hexdigest()))
    return target, support


def _participant_predictions(target, support, predictions):
    _require(predictions.shape == target.shape and np.isfinite(predictions).all())
    err = np.square(predictions.astype(np.float64) - target)
    _require(np.isfinite(err).all())
    return tuple(ParticipantStats(name, person, HORIZONS[j], math.fsum(err[indices, j]),
                                  len(indices), fingerprint)
                 for name, person, j, indices, fingerprint in support)


def _contrasts(role, records):
    output = {}
    for setting, cohorts in SETTINGS:
        if (setting == "holdout") != (role == "holdout"):
            continue
        subset = {k: [r for r in v if r.cohort in cohorts] for k, v in sorted(records.items())}
        point = {k: absolute(v, expected_cohorts=cohorts) for k, v in subset.items()}
        contrasts = {k: compare(subset["primary"], v, expected_cohorts=cohorts)
                     for k, v in subset.items() if k != "primary"}
        output[setting] = dict(absolute=point, primary_minus_comparator=contrasts)
    return output

@dataclass(frozen=True)
class ChronosProtocol:
    """Record the approved runtime and samples before scoring either history."""
    source_sha256: str
    environment_sha256: str
    device: str
    test: str
    holdout: str

    def digest(self, design):
        _require(type(design) is FamilyDesign and type(self.device) is str
                 and self.device in ("cpu", "cuda:0") and self.test != self.holdout)
        _sha(self.source_sha256, self.environment_sha256, self.test, self.holdout)
        fields = [design.digest(), MODEL_REVISION, WEIGHTS_SHA256, self.source_sha256,
                  self.environment_sha256, self.device, self.test, self.holdout, 512, 6, 16, 20, 42]
        header = json.dumps(fields, separators=(",", ":")).encode()
        return sha256(b"chronos-protocol-v1\0" + header).hexdigest()


def _role(role, population, pins, runs, receipts, design, protocol):
    _require(type(runs) is dict and type(receipts) is dict
             and set(runs) == set(receipts) == {512, 6}
             and all(type(i) is int for i in (*runs, *receipts)))
    _validate(role, population, design, pins)
    sample = outer_sample(population.rows, expected_inputs=getattr(design, role).inputs)
    _require(sample.binding == getattr(protocol, role))
    for history in (512, 6):
        run = runs[history]
        _require(type(run) is FrozenChronos and run.history == history
                 and run.partition == role and run.device == protocol.device
                 and run.source_sha256 == protocol.source_sha256
                 and run.environment_sha256 == protocol.environment_sha256)
        run.reverify(sample, expected_sha256=receipts[history])

    target, support = _references(population.rows, sample)
    selected = np.asarray(sample.indices, dtype=np.int64)
    cols = np.asarray(HORIZONS) // 5 - 1
    records = {}
    for name, point in population.points.items():
        y = point.predictions[selected]
        values = y[:, cols] if name in _NEURAL else y
        records[name] = _participant_predictions(target, support, values)
    for history in (512, 6):
        values = runs[history].predictions[:, cols]
        records[f"chronos_{history}"] = _participant_predictions(target, support, values)
    return (dict(original_origins=sample.population, original_participants=sample.people,
                 sampled_origins=len(sample.indices), sampled_participants=sample.eligible_people),
            records)


def chronos_comparison(*, purpose, design, protocol, expected_protocol_sha256, prediction_pins,
                       chronos_pins, runs, test, holdout):
    """Paired RMSE and pointwise intervals, conditional on the selected sample.

    Use the same independently retained prediction_pins as verified_forecasts.
    runs and chronos_pins are keyed by partition and then integer history (512, 6).
    The protocol pins a design and two independently reviewed sample bindings.
    Only cohort-level and setting-level results and counts are returned.
    """
    _require(purpose == "outer_frozen" and type(protocol) is ChronosProtocol
             and type(design) is FamilyDesign and all(
                 type(z) is dict and set(z) == {"test", "holdout"}
                 for z in (prediction_pins, chronos_pins, runs)))
    _sha(expected_protocol_sha256)
    _require(protocol.digest(design) == expected_protocol_sha256)
    coverage, data, settings = {}, {}, {}
    for role, population in (("test", test), ("holdout", holdout)):
        coverage[role], data[role] = _role(
            role, population, prediction_pins[role], runs[role], chronos_pins[role], design, protocol)
    for role, records in data.items():
        settings.update(_contrasts(role, records))
    return dict(coverage=coverage, settings=settings, units="mg/dL", seed=42, draws=10000,
                sample_cap=128, complete_horizons_minutes=list(HORIZONS),
                contrast="primary RMSE minus comparator RMSE",
                uncertainty="pointwise 95% participant intervals conditional on sampled origins")
