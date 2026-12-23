"""Descriptive source coverage, without fitting models or scoring outcomes.

Use each native visit once before internal partitioning. Report time inside
the supplied recording periods separately from the first-to-last span.
No times, file paths, subject keys or individual-level measurements in output.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from data.partitions import assign
from data.recordings import inventory
from data.windows import cohort
from pipeline.native_data import SOURCES, read_groups


MINUTE = 60_000_000_000
DAY = 1440 * MINUTE
EVENTS = ("bolus", "carbInput")


def _times(series):
    return pd.DatetimeIndex(series).as_unit("ns").asi8


def _summary(values):
    if not len(values):
        return None
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Invalid distribution")
    quantiles = np.quantile(a, [.25, .5, .75, .9, .95])
    return dict(n=len(a), mean=float(a.mean()),
                **dict(zip(("p25", "median", "p75", "p90", "p95"), quantiles.tolist())))


def _visit(frame, cadence):
    # Match Series duplicate/conflict policy without constructing forecasting windows.
    valid = frame.cbg.gt(0) & np.isfinite(frame.cbg)
    raw = frame.loc[valid, ["timestamp", "cbg"]]
    distinct = raw.drop_duplicates()
    conflict = distinct.timestamp.duplicated(keep=False)
    ts = np.sort(_times(distinct.loc[~conflict, "timestamp"]))
    if not len(ts) or np.any(np.diff(ts) <= 0) or cadence not in (5, 15):
        raise ValueError("No usable native series or invalid cadence")
    intervals = np.diff(ts)
    step = cadence * MINUTE
    # Missing nominal slots, nearest integer with ties up. Do not bridge visits.
    skipped = np.maximum((intervals + step // 2) // step - 1, 0)
    missing = skipped[skipped > 0]
    events = {}
    for name in EVENTS:
        available = frame.get("available_at", frame.timestamp)
        ok = (frame[name].gt(0) & np.isfinite(frame[name])
              & available.le(pd.Timestamp(int(ts[-1]), tz=frame.timestamp.dt.tz)))
        when = np.unique(_times(frame.loc[ok, "timestamp"]))
        when = when[(when >= ts[0]) & (when <= ts[-1])]
        events[name] = (len(when), np.diff(when) / MINUTE / 60)
    return dict(first=int(ts[0]), last=int(ts[-1]), count=len(ts),
                duplicates=len(raw) - len(distinct),
                conflicts=int(distinct.loc[conflict, "timestamp"].nunique()),
                short=int((intervals < step // 2).sum()),
                nominal=int((abs(intervals - step) <= 2 * MINUTE).sum()),
                five=int((abs(intervals - 5 * MINUTE) <= 2 * MINUTE).sum()),
                fifteen=int((abs(intervals - 15 * MINUTE) <= 2 * MINUTE).sum()),
                missing=missing, events=events)


def _cohort(visits, cadence):
    people = defaultdict(list)
    for person, visit in visits:
        people[person].append(visit)
    series = [v for _, v in visits]
    counts = sum(v["count"] for v in series)
    gaps = np.concatenate([v["missing"] for v in series])
    skipped = int(gaps.sum())
    spans, elapsed, equivalent, coverage = [], [], [], []
    overlapping = 0
    for group in people.values():
        group.sort(key=lambda v: v["first"])
        if any(a["last"] >= b["first"] for a, b in zip(group, group[1:])):
            overlapping += 1
        spans.append((max(v["last"] for v in group) - group[0]["first"]) / DAY)
        elapsed.append(sum(v["last"] - v["first"] for v in group) / DAY)
        n = sum(v["count"] for v in group)
        equivalent.append(n * cadence / 1440)
        coverage.append(n / (n + sum(int(v["missing"].sum()) for v in group)))
    rows = {}
    for name in EVENTS:
        pairs = [v["events"][name] for v in series]
        rows[name] = dict(people=sum(any(v["events"][name][0] for v in g)
                                     for g in people.values()),
                          visits=sum(n > 0 for n, _ in pairs),
                          times=sum(n for n, _ in pairs),
                          between_hours=_summary(np.concatenate([t for _, t in pairs])))
    return dict(people=len(people), visits=len(series), overlapping_people=overlapping,
                cadence_minutes=cadence, readings=counts,
                duplicates=sum(v["duplicates"] for v in series),
                conflicts=sum(v["conflicts"] for v in series),
                short_intervals=sum(v["short"] for v in series),
                nominal_intervals=sum(v["nominal"] for v in series),
                five_min_intervals=sum(v["five"] for v in series),
                fifteen_min_intervals=sum(v["fifteen"] for v in series),
                missing_slots=skipped, pooled_missing_fraction=skipped / (counts + skipped),
                gap_minutes=_summary(gaps * cadence),
                gaps_at_least_hour=int((gaps * cadence >= 60).sum()),
                gaps_at_least_day=int((gaps * cadence >= 1440).sum()),
                elapsed_days=_summary(elapsed), calendar_span_days=_summary(spans),
                nominal_reading_days=_summary(equivalent),
                participant_coverage=_summary(coverage), recorded_events=rows)


def summarize(root, *, sources=SOURCES):
    catalog = inventory(root, sources)
    roles = assign(list(catalog.values()))
    groups = defaultdict(list)
    cadences = {}
    partition = defaultdict(lambda: defaultdict(set))
    for record, frame in read_groups(catalog.values()):
        name = cohort(record.dataset)
        if cadences.setdefault(name, record.cadence) != record.cadence:
            raise ValueError("Mixed nominal cadence")
        groups[name].append((record.participant_key, _visit(frame, record.cadence)))
        partition[name][roles[record.key]].add(record.participant_key)
    if {cohort(x) for x in sources} != set(groups):
        raise ValueError("Missing source")
    result = {}
    for name in sorted(groups):
        summary = _cohort(groups[name], cadences[name])
        summary["source_partition_people"] = {
            k:len(v) for k, v in sorted(partition[name].items())}
        result[name] = summary
    return result


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with Path(sys.argv[2]).open("x", encoding="utf-8") as out:
            json.dump(summarize(Path(sys.argv[1])), out, indent=2, allow_nan=False)
            out.write("\n")
    except Exception as exc:
        print("Inventory unsuccessful", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
