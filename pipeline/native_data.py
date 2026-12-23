"""Build disjoint native datasets without touching the legacy cache."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from data.partitions import HOLDOUT, assign, temporal_split
from data.recordings import inventory
from data.windows import Series, Settings, TrainingStats, Windows, cohort
from dataloaders.native_sources import read_native

SOURCES = ("Ohio2018", "Ohio2020", "Tidepool_SAP100", "Tidepool_HCL150",
           "T1DEXI", "AI4Food", "Shanghai_T2DM", "Glucobench_Colas",
           "Glucobench_Hall", "Glucobench_Weinstock", "Glucobench_Broll",
           "Glucobench_Dubosson", "Shanghai_T1DM")


DEVELOPMENT = frozenset(cohort(name) for name in SOURCES if name not in HOLDOUT)


def read_groups(records):
    """Read shared tables once. Selection is by full source ID."""
    files = defaultdict(list)
    for r in records:
        files[r.path].append(r)
    for path, group in files.items():
        if group[0].dataset.startswith("Glucobench_"):
            table = pd.read_csv(path, usecols=["id", "time", "gl"], dtype={"id": str})
            wanted = {r.person: r for r in group}
            for name, rows in table.groupby("id", sort=False):
                if name in wanted:
                    r = wanted.pop(name)
                    yield r, read_native(r.dataset, rows)
            if wanted:
                raise ValueError("Missing source participant")
        else:
            if len(group) != 1:
                raise ValueError("Recording file reused")
            yield group[0], group[0].read()


def prepare(root, settings=Settings(), *, sources=SOURCES, evaluation=False):
    """Use supplied test membership. Never construct test windows by default."""
    catalog = inventory(Path(root), sources)
    roles = assign(list(catalog.values()), seed=settings.seed)
    chosen = [r for r in catalog.values()
              if evaluation or roles[r.key] not in ("test", "holdout")]
    blocks = defaultdict(list)
    bounds = {}
    for record, frame in read_groups(chosen):
        role = roles[record.key]
        if role == "temporal":
            train, validation = temporal_split(frame)
            pieces = (("train", train), ("validation", validation))
        else:
            pieces = ((role, frame),)
        for split, data in pieces:
            if data.empty:
                raise ValueError(f"Empty {split} recording in {record.dataset}")
            s = Series(record, split, data, settings)
            if not len(s.times):
                raise ValueError(f"No valid CGM in {record.dataset}")
            bounds[record.key, split] = (int(s.times[0]), int(s.times[-1]))
            blocks[split].append(s)

    people = defaultdict(dict)
    for (key, split), interval in sorted(bounds.items()):
        if roles[key] == "temporal" or key[0].startswith(("Ohio", "Tidepool_")):
            people[key[:2]][split] = interval
    for history in people.values():
        ordered = [history[k] for k in ("train", "validation", "test") if k in history]
        if any(a[1] >= b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Temporal partitions overlap in source CGM time")

    for group in blocks.values():
        group.sort(key=lambda s: s.record.key)
    # Include all source roles and only development boundaries in the digest.
    # Test observations cannot influence checkpoint compatibility.
    manifest = [(key, roles[key], bounds.get((key, "train")),
                 bounds.get((key, "validation"))) for key in sorted(roles)]
    digest = sha256(json.dumps(manifest).encode()).hexdigest()
    return dict(blocks), digest


def datasets(blocks, *, frozen=None):
    if frozen is None and {"test", "holdout"} & blocks.keys():
        raise ValueError("Load frozen training statistics before evaluation")
    stats = (TrainingStats(blocks["train"]) if frozen is None else
             TrainingStats.from_state(frozen))
    return {name: Windows(series, stats, augment=name == "train")
            for name, series in blocks.items()}


def coverage(blocks):
    """Aggregate counts only, excluding participant identifiers."""
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for split, series in blocks.items():
        for s in series:
            row = totals[s.record.dataset, split]
            row[0] += 1
            row[1] += int(bool(len(s.origins)))
            row[2] += len(s.origins)
            row[3] += s.conflicts
    return dict(totals)


def main():
    """Read-only source preflight. No model or checkpoint is constructed."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    cfg = parser.parse_args()
    blocks, digest = prepare(cfg.root, Settings(seed=cfg.seed, stride=cfg.stride))
    print("Split digest", digest)
    print("source partition recordings eligible_recordings origins conflicting_times")
    for key, row in sorted(coverage(blocks).items()):
        print(*key, *row)
    for name in ("train", "validation"):
        present = {s.cohort for s in blocks[name] if len(s.origins)}
        if present != DEVELOPMENT:
            raise ValueError(f"Missing cohort in {name}")
    print("Training observation counts", *TrainingStats(blocks["train"]).count)


if __name__ == "__main__":
    main()
