"""Fixed outer boundaries, then a deterministic training-only validation split."""
from collections import defaultdict
from random import Random

import pandas as pd

HOLDOUT = {"Glucobench_Broll", "Glucobench_Dubosson", "Shanghai_T1DM"}
TEMPORAL = {"Ohio2018", "Ohio2020", "Tidepool_SAP100", "Tidepool_HCL150"}


def _outer(name, records):
    people = {r.person for r in records}
    if name == "T1DEXI":
        root = records[0].path.parent.parent
        train, test = [{p.stem for p in (root / ("T1DEXI-" + part)).glob("*.csv")}
                       for part in ("training", "testing")]
        if train & test or train | test != {r.visit for r in records}:
            raise ValueError("Inconsistent T1DEXI source partitions")
        included = {r.person for r in records if r.visit in train}
        if any(r.person in included and r.visit in test for r in records):
            raise ValueError("T1DEXI participant crosses partitions")
        return included
    if name == "AI4Food":
        return {p for p in people if int(p.split("_")[-1]) < 84962}
    if name == "Shanghai_T2DM":
        return {p for p in people if int(p) < 2090}
    if name in {"Glucobench_Hall", "Glucobench_Colas", "Glucobench_Weinstock"}:
        # Legacy loader inferred integer IDs for Colas and Weinstock only.
        ordered = sorted(people, key=str if name.endswith("_Hall") else int)
        return set(ordered[:int(.9 * len(ordered))])
    raise ValueError(f"No predefined split for {name}")


def assign(records, *, seed=42):
    groups = defaultdict(list)
    roles = {}
    for r in records:
        groups[r.dataset].append(r)
    for name, group in groups.items():
        if name in HOLDOUT:
            roles.update({r.key: "holdout" for r in group})
        elif name in TEMPORAL:
            train, test = ("training", "testing") if name.startswith("Ohio") else ("train", "test")
            participants = {r.person for r in group}
            if {(r.person, r.visit) for r in group} != {
                    (p, v) for p in participants for v in (train, test)}:
                raise ValueError(f"Missing paired source period in {name}")
            roles.update({r.key: "temporal" if r.visit == train else "test" for r in group})
        else:
            pool = _outer(name, group)
            if len(pool) < 2:
                raise ValueError("Insufficient development participants")
            valid = set(Random(f"{seed}:{name}").sample(sorted(pool), max(1, round(len(pool)/10))))
            for r in group:
                roles[r.key] = ("validation" if r.person in valid else
                                "train" if r.person in pool else "test")
    if len(roles) != sum(map(len, groups.values())):
        raise ValueError("Duplicate recording")
    return roles


def temporal_split(frame):
    times = frame.loc[frame.cbg.gt(0), "timestamp"]
    last = times.max()
    cut = last - max(pd.Timedelta(days=10), (last - times.min()) / 10)
    if not (times <= cut).any() or not (times > cut).any():
        raise ValueError("Insufficient history for temporal validation")
    available = frame.get("available_at", frame.timestamp)
    # Intervals crossing the boundary cannot contribute to either side.
    return (frame.loc[(frame.timestamp <= cut) & (available <= cut)],
            frame.loc[frame.timestamp > cut])
