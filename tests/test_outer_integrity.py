"""Synthetic outer-boundary probes. No source files, weights or scoring.

The private helpers illustrate independent preflight checks. Review collisions
against source identity and clock conventions before treating them as leakage.
Existing validation-only checks remain in force.
"""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.partitions import HOLDOUT, assign
from data.recordings import Recording
from data.windows import Series, Settings, STEP, TrainingStats, Windows
from pipeline import native_data
from trainers.native_run import validation_scenario
from trainers.origin_stats import ValidationRows
from trainers.validation_perturbations import validation_view


CFG = Settings(steps=48)
BASE = pd.Timestamp("2020-01-01", tz="UTC")


def record(name, visit, person="synthetic"):
    return Recording(name, person, visit, Path("unused"), Clinical(name))


def frame(day=0, n=64, minutes=5):
    time = pd.date_range(BASE + pd.Timedelta(days=day), periods=n, freq=f"{minutes}min")
    return pd.DataFrame(dict(timestamp=time, available_at=time, cbg=np.full(n, 110.)))


def periods(year="Ohio2018", day=0):
    return {record(year, "training"): frame(day, 12*288),
            record(year, "testing"): frame(day+12)}


def prepare(rows, evaluation=True):
    catalog = {r.key: r for r in rows}
    with patch.object(native_data, "inventory", return_value=catalog), patch.object(
            native_data, "read_groups", side_effect=lambda rs: ((r, rows[r]) for r in rs)):
        return native_data.prepare("unused", CFG, evaluation=evaluation)


def check_temporal(rows):
    # Fixture identity is known across years. Real sources need a verified crosswalk.
    grouped = {}
    for r, f in rows.items():
        key = ("Ohio" if r.dataset.startswith("Ohio") else r.dataset, r.person)
        if (f.available_at < f.timestamp).any():
            raise ValueError("reversed interval")
        bounds = f.timestamp.min(), f.available_at.max()
        grouped.setdefault(key, []).append((bounds, r.visit))
    for intervals in grouped.values():
        for ((_, end), _), ((start, _), _) in zip(sorted(intervals), sorted(intervals)[1:]):
            if end >= start:
                raise ValueError("raw interval collision")
        if max(end for (_, end), v in intervals if v == "training") >= min(
                start for (start, _), v in intervals if v == "testing"):
            raise ValueError("later development period")


def check_outer(view, expected):
    # Synthetic regular-cadence fixtures only. In real data, audit deviations
    # separately from missing slots and prespecify acceptable jitter.
    markers = ("scenario", "scenario_seed", "_chronos_sample", "_chronos_split", "_chronos_support")
    if any(hasattr(item, k) for item in (view, *view.series) for k in markers):
        raise ValueError("marked view")
    keys = [s.record.key for s in view.series]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("missing or duplicate visit")
    for s in view.series:
        role = "holdout" if s.record.dataset in HOLDOUT else "test"
        if view.partition != role or s.partition != role:
            raise ValueError("wrong role")
        if np.median(np.diff(s.times)) != s.cadence * STEP:
            raise ValueError("cadence mismatch")
        if not np.array_equal(s.origins, s._origins()):
            raise ValueError("origin subset")


class OuterIntegrity(unittest.TestCase):
    def test_official_period_and_digest_scope(self):
        rows = periods()
        test = record("Ohio2018", "testing")
        with self.assertRaises(ValueError):
            assign([record("Ohio2018", "training")])
        dev, digest = prepare(rows, False)
        self.assertEqual(set(dev), {"train", "validation"})
        blocks, before = prepare(rows)
        self.assertEqual(before, digest)
        self.assertEqual(blocks["test"][0].record.key, test.key)
        rows[test].loc[30, "cbg"] += 1
        changed, after = prepare(rows)
        self.assertEqual(before, after)  # source split is not an evaluation content pin
        self.assertNotEqual(blocks["test"][0].values[30], changed["test"][0].values[30])
        rows[test] = frame(11)
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare(rows)

    def test_external_membership_and_whole_people(self):
        candidates = [record("T1DEXI", name, name.split("_")[0])
                      for name in ("a_one", "b_one", "c_one", "c_two")]
        def membership(train, test):
            # Supply synthetic filename sets in place of both source directories.
            names = [[Path(x+".csv") for x in subset] for subset in (train, test)]
            with patch.object(Path, "glob", side_effect=names):
                return assign(candidates)
        roles = membership(["a_one", "b_one"], ["c_one", "c_two"])
        self.assertEqual([roles[r.key] for r in candidates[2:]], ["test", "test"])
        with self.assertRaisesRegex(ValueError, "crosses"):
            membership(["a_one", "b_one", "c_two"], ["c_one"])
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            membership(["a_one", "b_one"], ["c_one"])
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            membership(["a_one", "b_one"], ["b_one", "c_one", "c_two"])
        for source, prefix, edge in (("Shanghai_T2DM", "", 2090), ("AI4Food", "group_", 84962)):
            rows = [record(source, visit, prefix + str(person))
                    for person in range(edge-2, edge+1) for visit in ("one", "two")]
            for seed in (42, 43):
                roles = assign(rows, seed=seed)
                self.assertEqual({key for key, role in roles.items() if role == "test"},
                                 {r.key for r in rows[-2:]})
                for i in (0, 2, 4):
                    self.assertEqual(roles[rows[i].key], roles[rows[i+1].key])

    def test_cross_year_collision(self):
        rows = periods() | periods("Ohio2020", 12)
        with self.assertRaisesRegex(ValueError, "collision"):
            check_temporal(rows)
        blocks, _ = prepare(rows)
        earlier = next(s for s in blocks["test"] if s.record.dataset == "Ohio2018")
        later = next(s for s in blocks["train"] if s.record.dataset == "Ohio2020")
        self.assertEqual(earlier.cohort, later.cohort)
        self.assertEqual(earlier.times[0], later.times[0])

    def test_boundary_conflict_and_delayed_interval(self):
        train, test = record("Ohio2018", "training"), record("Ohio2018", "testing")
        for event in (False, True):
            rows = periods()
            last = rows[train].timestamp.max()
            if event:
                extra = pd.DataFrame(dict(timestamp=[last], available_at=[last+pd.Timedelta(minutes=15)],
                                          cbg=[np.nan], bolus=[1.]))
                rows[train] = pd.concat([rows[train], extra], ignore_index=True)
            else:
                extra = pd.DataFrame(dict(timestamp=[last]*2, available_at=[last]*2, cbg=[90., 120.]))
                rows[test] = pd.concat([extra, rows[test]], ignore_index=True)
            with self.assertRaisesRegex(ValueError, "collision"):
                check_temporal(rows)
            blocks, _ = prepare(rows)
            self.assertLess(blocks["validation"][0].times[-1], blocks["test"][0].times[0])
            self.assertEqual(blocks["test"][0].conflicts, int(not event))

    def test_transfer_coverage_and_markers(self):
        stats = TrainingStats([Series(record("Ohio2018", "training"), "train", frame(), CFG)])
        for name in sorted(HOLDOUT):
            r = record(name, "source")
            self.assertEqual(assign([r])[r.key], "holdout")
            s = Series(r, "holdout", frame(minutes=r.cadence), CFG)
            short = Series(record(name, "short"), "holdout", frame(n=3, minutes=r.cadence), CFG)
            view = Windows([s, short], stats)
            check_outer(view, {r.key})
            with self.assertRaisesRegex(ValueError, "missing"):
                check_outer(view, {r.key, short.record.key})
            with self.assertRaises(ValueError):
                ValidationRows(view)
            with self.assertRaises(ValueError):
                validation_view(view, "cgm_outage_30")
            for item in (view, s):
                for marker in ("scenario", "scenario_seed", "_chronos_sample",
                               "_chronos_split", "_chronos_support"):
                    setattr(item, marker, True)
                    with self.assertRaisesRegex(ValueError, "marked"):
                        check_outer(view, {r.key})
                    delattr(item, marker)
            s.origins = s.origins[::2]
            subset = Windows([s], stats)
            self.assertIsNone(validation_scenario(subset))
            with self.assertRaisesRegex(ValueError, "subset"):
                check_outer(subset, {r.key})

    def test_cadence_and_outage(self):
        r = record("Shanghai_T1DM", "v")
        stats = TrainingStats([Series(record("Ohio2018", "training"), "train", frame(), CFG)])
        dense = Series(r, "holdout", frame(), CFG)
        with self.assertRaisesRegex(ValueError, "cadence"):
            check_outer(Windows([dense], stats), {r.key})
        f = frame(minutes=15)
        missing = f.timestamp.iloc[20].value
        s = Series(r, "holdout", f.drop(index=20), CFG)
        check_outer(Windows([s], stats), {r.key})
        self.assertFalse(np.any((s.origins >= missing) & (s.origins < missing+24*STEP)))
        self.assertIn(missing+24*STEP, s.origins)
        self.assertTrue(np.isnan(s.targets(missing-6*STEP)[0][5]))


if __name__ == "__main__":
    unittest.main()
