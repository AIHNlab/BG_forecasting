"""Private Dubosson-only sensitivity. Never replace the primary holdout.

Run sensitivity_manifest first with independently approved primary pins.
Independently audit the release and retain the sensitivity hashes separately
before requesting sensitivity_rows. Keep all sources and blocks immutable.
The output is for separate frozen inference only, never fitting or selection.
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from data.clinical import baseline
from data.recordings import Recording, _GLUCOBENCH, _dubosson_exclusions, inventory
from data.windows import Series, Settings, Windows
from dataloaders.native_sources import read_native
from pipeline.outer_manifest import _add, _bind, _check_series, _pin, _require, verify_outer
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows


_NAME = "Glucobench_Dubosson"


@dataclass(frozen=True, repr=False)
class SensitivityManifest:
    retained: dict
    added: dict
    total: dict
    source_sha256: str
    content_sha256: str
    ordered_inputs: str


def _content(group):
    h = sha256(b"dubosson-cleaned-v1\0")
    counts = Counter()
    for s in group:
        counts.update(_bind(h, s))
    # This shared source has exactly one visit per participant.
    counts["people"] = counts["visits"]
    counts["eligible_people"] = counts["visits"] - counts["zero_origins"]
    return h.hexdigest(), dict(counts)


def _assemble(root, blocks, *, split, expected_split, expected_content_sha256,
              frozen, scaler_sha256, primary_inputs, audited_tails=None):
    _pin(primary_inputs)
    primary = verify_outer(blocks, role="holdout", split=split, expected_split=expected_split,
                           expected_content_sha256=expected_content_sha256, frozen=frozen,
                           scaler_sha256=scaler_sha256, audited_tails=audited_tails)
    _require(input_digest(primary) == primary_inputs, "primary holdout order")
    originals = sorted((s for s in blocks["holdout"] if s.record.dataset == _NAME),
                       key=lambda s: s.record.key)
    source, fields = _GLUCOBENCH["Dubosson"]
    path = Path(root) / "Glucobench" / (source + ".csv")
    _require(not fields and all(s.record.path == path for s in originals), "shared source")
    try:
        catalog = inventory(root, [_NAME])
        raw = path.read_bytes()
        table = pd.read_csv(BytesIO(raw), usecols=["id", "time", "gl"], dtype={"id": str})
        excluded = _dubosson_exclusions(table.id)
        series = []
        for person, group in table.groupby("id"):
            # Same metadata allowlist as _glucobench and cleaning as read_groups.
            r = Recording(_NAME, person, "source", path, baseline(_NAME, group[["id"]].iloc[0]))
            s = Series(r, "holdout", read_native(_NAME, group), Settings())
            _check_series(s, "holdout")
            series.append(s)
        retained = [s for s in series if s.record.key in catalog]
        added = [s for s in series if s.record.key not in catalog]
        _require(len(retained) == 7 and len(added) == 2
                 and {s.record.person for s in added} == excluded,
                 "release exclusions")
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        raise ValueError("Invalid Dubosson sensitivity source or membership") from None

    _require([s.record.key for s in originals] == sorted(catalog)
             == [s.record.key for s in retained], "primary membership")
    retained_hash, counts = _content(retained)
    _require(retained_hash == _content(originals)[0]
             and input_digest(Windows(retained, primary.stats))
             == input_digest(Windows(originals, primary.stats)), "retained input identity")
    cleaned, total = _content(series)
    source_hash = sha256(raw).hexdigest()
    data = Windows(series, primary.stats)
    ordered = input_digest(data)
    h = sha256(b"dubosson-all-released-v1\0")
    _add(h, [split, expected_content_sha256, scaler_sha256, primary_inputs,
             source_hash, retained_hash, cleaned, ordered])
    report = SensitivityManifest(counts, _content(added)[1], total, source_hash,
                                 h.hexdigest(), ordered)
    return report, data


def sensitivity_manifest(root, blocks, **primary):
    """Return only private aggregate counts and pins, including short visits."""
    return _assemble(root, blocks, **primary)[0]


def sensitivity_rows(root, blocks, *, sensitivity_content_sha256,
                     sensitivity_inputs, **primary):
    """Rebuild against both independent sensitivity pins. No primary pooling."""
    _pin(sensitivity_content_sha256)
    _pin(sensitivity_inputs)
    report, data = _assemble(root, blocks, **primary)
    _require(report.content_sha256 == sensitivity_content_sha256
             and report.ordered_inputs == sensitivity_inputs, "sensitivity pins")
    return _OuterRows(data, partition="holdout", settings=Settings(),
                      expected_cohorts={_NAME}, expected_visits=[s.record.key for s in data.series])
