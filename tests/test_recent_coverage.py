"""Synthetic coverage and replay tests. No external inputs or model runs."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from data.partitions import HOLDOUT
from data.recordings import Recording
from data.windows import HORIZONS, STEP, Series, Settings, Windows
from pipeline.native_data import DEVELOPMENT
from pipeline.outer_manifest import outer_manifest, verify_outer
from pipeline.recent_coverage import recent_coverage, verify_recent_coverage
from test_outer_manifest import synthetic
from trainers.outer_forecasts import _OuterRows


FIVE = "Glucobench_Broll"
FIFTEEN = "Shanghai_T1DM"
TWO_HOURS = 24 * STEP
TOL = 120 * 10**9
ZERO = dict(origins=0, visits=0, people=0)


def history(cadence, count):
    """First measured at zero, then count native slots ending at two hours."""
    return np.r_[0, 24 - np.arange(count)[::-1] * cadence] * STEP


class RecentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.split = synthetic()

    def setUp(self):
        self.blocks = deepcopy(self.base)

    def visit(self, name, offsets, role="holdout", visit="short"):
        group = self.blocks[role]
        i = next(i for i, s in enumerate(group) if s.record.dataset == name
                 and (role == "test" or s.record.visit == visit))
        old = group[i]
        times = pd.to_datetime(old.times[0] + offsets, utc=True)
        frame = pd.DataFrame(dict(timestamp=times, cbg=100. + np.arange(len(times)), bolus=1.,
                                  carbInput=10., bolus_gap=offsets == TWO_HOURS))
        group[i] = Series(old.record, role, frame, Settings())
        return group[i]

    def pins(self, role="holdout", **kwargs):
        frozen = dict(mean=[110., 1., 10.], scale=[10., 1., 2.], count=[120, 6, 4], tokens=["type1"])
        scaler = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        manifest = outer_manifest(self.blocks, split=self.split, **kwargs)
        return dict(role=role, split=self.split, expected_split=self.split,
                    expected_content_sha256=manifest.content_sha256, frozen=frozen,
                    scaler_sha256=scaler, **kwargs)

    def scan(self, role="holdout"):
        pins = self.pins(role)
        report = recent_coverage(self.blocks, **pins)
        pins.update(expected_coverage_sha256=report.coverage_sha256)
        return report, verify_recent_coverage(self.blocks, **pins), pins

    def test_empty_support_and_independent_denominators(self):
        with patch("data.windows.TrainingStats.__init__", side_effect=AssertionError):
            for role, cohorts in (("test", DEVELOPMENT), ("holdout", HOLDOUT)):
                report, rows, pins = self.scan(role)
                self.assertEqual(report.role, role)
                self.assertEqual(set(report.coverage), cohorts)
                self.assertEqual(rows.stats.state(), pins["frozen"])
                self.assertEqual(len(rows), 0)
                with self.assertRaises(IndexError):
                    rows[0]
                for group in report.coverage.values():
                    for name in ("incomplete", "below_75", "targets_30", "targets_60", "targets_120"):
                        self.assertEqual(group[name], ZERO)
                    # Complete histories at 115 or 105 minutes still count as warmup.
                    self.assertEqual(group["primary"]["origins"],
                                     group["complete"]["origins"] + group["primary"]["visits"])
                self.assertNotIn(report.coverage_sha256, repr(rows) + repr(report))
                self.assertNotIn(self.split, json.dumps(report.coverage))

    def test_native_bounds_terminal_no_primary_and_no_target_filter(self):
        baseline = recent_coverage(self.blocks, **self.pins()).coverage
        for n5, n15, kind in ((17, 5, "below_75"), (18, 6, "incomplete"),
                               (23, 7, "incomplete"), (24, 8, "complete")):
            for name, cadence, n in ((FIVE, 1, n5), (FIFTEEN, 3, n15)):
                self.visit(name, history(cadence, n))
            report, rows, _ = self.scan()
            self.assertEqual(len(rows), 2 if kind == "incomplete" else 0)
            for name, cadence, n in ((FIVE, 1, n5), (FIFTEEN, 3, n15)):
                group = report.coverage[name]
                self.assertEqual(group["cadence_minutes"], 5 * cadence)
                self.assertEqual(group["measured"], dict(origins=56+n+1, visits=2, people=2))
                self.assertEqual(group[kind]["origins"], baseline[name][kind]["origins"] + 1)
                self.assertEqual(group["incomplete"], group["incomplete_no_primary"])
                parts = ("warmup", "complete", "below_75", "incomplete")
                self.assertEqual(sum(group[k]["origins"] for k in parts), group["measured"]["origins"])
                for step in HORIZONS:
                    self.assertEqual(group[f"targets_{step * 5}"], ZERO)
            if len(rows):
                self.assertEqual([r["native_slots"] for r in rows], [n5, n15])
                self.assertTrue(all(np.isnan(r["future"]).all() for r in rows))
                self.assertEqual([r["dataset"] for r in rows], [FIVE, FIFTEEN])
                self.assertTrue(all(r["visit"] == "short" for r in rows))

    def test_tolerance_ties_native_rows_and_future_invariance(self):
        for name, cadence in ((FIVE, 1), (FIFTEEN, 3)):
            n = 24 // cadence
            past = history(cadence, n-1)
            past[-4] += TOL + 1  # outside by one ns
            tie = past[-3]
            past = np.sort(np.r_[past[past != tie], tie-TOL, tie+TOL])
            before = self.visit(name, past)
            self.assertEqual(len(before.origins), 0)
            _, rows, _ = self.scan()
            initial = next(r for r in rows if r["dataset"] == name)
            self.assertEqual(initial["native_slots"], n-2)
            self.assertTrue(np.isnan(initial["future"]).all())

            future = TWO_HOURS + np.array([6*STEP-TOL, 6*STEP+TOL, 12*STEP+TOL+1, 24*STEP+TOL])
            s = self.visit(name, np.r_[past, future])
            report, rows, _ = self.scan()
            selected = [r for r in rows if r["dataset"] == name]
            first = selected[0]
            for key in ("origin", "x", "observed", "padding", "metadata", "native_slots"):
                np.testing.assert_equal(first[key], initial[key])
            self.assertEqual(first["origin"], s.times[0] + TWO_HOURS)
            self.assertEqual(first["observed"][-24:, 0].sum(), n-2)
            self.assertEqual(first["interpolated"].any(), cadence == 3)
            self.assertEqual(first["x"][-1, 1], -9.)  # documented outage
            self.assertEqual(first["x"][-1, 2], 0.)
            self.assertFalse(first["masked"].any())
            pos = s.times.searchsorted(s.times[0] + tie-TOL)
            self.assertEqual(first["x"][-1-2*cadence, 0], np.float32((s.values[pos]-110.)/10.))
            np.testing.assert_equal(first["offsets"][[5, 11, 23]], [-120., np.nan, 120.])
            self.assertEqual(first["future"][5], s.values[len(past)])
            for step in HORIZONS:
                count = sum(np.isfinite(s.targets(row["origin"])[0][step-1]) for row in selected)
                self.assertEqual(report.coverage[name][f"targets_{step * 5}"]["origins"], count)

    def test_people_are_distinct_across_visits_and_specific_to_target_support(self):
        def record(*args):
            r = Recording(*args)
            if r.dataset == FIVE and r.visit == "short":
                return replace(r, person="1")
            return r

        with patch("test_outer_manifest.Recording", side_effect=record):
            self.blocks, self.split = synthetic()
        self.visit(FIVE, np.delete(np.arange(62), 4) * STEP, visit="v")
        self.visit(FIVE, history(1, 22) + 288 * STEP)
        report, rows, _ = self.scan()
        group = report.coverage[FIVE]
        self.assertEqual(group["incomplete"], dict(origins=len(rows), visits=2, people=1))
        self.assertEqual(group["incomplete_no_primary"], dict(origins=1, visits=1, people=1))
        for step in HORIZONS:
            self.assertEqual(group[f"targets_{step * 5}"],
                             dict(origins=len(rows)-1, visits=1, people=1))

    def test_warmup_and_cadence_for_new_visits(self):
        stamps = history(3, 7)
        stamps[-1] -= 1
        self.visit(FIFTEEN, stamps)
        self.assertEqual(len(self.scan()[1]), 0)
        s = self.visit(FIFTEEN, np.r_[0, np.arange(6, 25)] * STEP)
        self.assertEqual(len(s.origins), 0)
        pins = self.pins()
        with self.assertRaisesRegex(ValueError, "observed cadence"):
            recent_coverage(self.blocks, **pins)

    def test_test_partition_chunk_order_and_ordinary_reader_isolation(self):
        for name in ("Ohio2018", "Ohio2020", "AI4Food"):
            cadence = 3 if name == "AI4Food" else 1
            self.visit(name, np.delete(np.arange(62), 4) * STEP * cadence, "test")
        pins = self.pins("test")
        primary = verify_outer(self.blocks, **pins)
        saved = [s.origins.copy() for s in primary.series]
        report, rows, replay = self.scan("test")
        self.assertEqual(report.coverage["Ohio"]["incomplete"]["visits"], 2)
        self.assertEqual(report.coverage["Ohio"]["incomplete"]["people"], 2)
        for group in self.blocks.values():
            group.reverse()
        with patch("pipeline.recent_coverage._CHUNK", 3):
            self.assertEqual(recent_coverage(self.blocks, **pins), report)
            rows.reverify(self.blocks, **replay)
        self.assertEqual(rows.partition, "test")
        self.assertNotIsInstance(rows, Windows)
        with self.assertRaises(ValueError):
            _OuterRows(rows, partition="test", settings=Settings(), expected_cohorts=DEVELOPMENT,
                       expected_visits=[s.record.key for s in primary.series])
        for s, old in zip(primary.series, saved):
            np.testing.assert_array_equal(s.origins, old)
        keys = [(r["dataset"], r["person"], r["visit"], r["origin"]) for r in rows]
        self.assertEqual(keys, sorted(set(keys)))
        self.assertEqual({key[0] for key in keys}, {"Ohio2018", "Ohio2020", "AI4Food"})
        self.assertEqual(sum(len(b["origin"]) for b in DataLoader(rows, batch_size=5)), len(rows))
        self.assertEqual(verify_outer(self.blocks, **pins).stats.state(), rows.stats.state())

    def test_independent_pins_mutation_and_source_identity(self):
        s = self.visit(FIVE, history(1, 18))
        report, rows, replay = self.scan()
        bad = "a" * 64
        for key in ("split", "expected_split", "expected_content_sha256", "scaler_sha256",
                    "expected_coverage_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_recent_coverage(self.blocks, **(replay | {key: bad}))
        for role in ("train", "validation", "test"):
            with self.assertRaises(ValueError):
                verify_recent_coverage(self.blocks, **(replay | dict(role=role)))
        with self.assertRaises(ValueError):
            rows.series[0].origins[0] = s.times[0]
        with self.assertRaises(ValueError):
            rows.ends[0] = 0
        for role in self.blocks:
            source = self.blocks[role][0] if role != "holdout" else s
            with patch.object(source, "values", source.values + 1e-9):
                with self.assertRaisesRegex(ValueError, "approved content"):
                    rows.reverify(self.blocks, **replay)
                changed = recent_coverage(self.blocks, **self.pins())
                self.assertEqual(report.coverage, changed.coverage)
                self.assertNotEqual(report.coverage_sha256, changed.coverage_sha256)
        frozen = replay["frozen"] | dict(tokens=[])
        scaler = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Unapproved recent"):
            verify_recent_coverage(self.blocks, **(replay | dict(frozen=frozen, scaler_sha256=scaler)))
        with self.assertRaisesRegex(ValueError, "Changed recent"):
            rows.reverify(deepcopy(self.blocks), **replay)
        rows.stats.mean[0] += 1.
        with self.assertRaisesRegex(ValueError, "Changed recent"):
            rows.reverify(self.blocks, **replay)

    def test_split_provenance_and_audited_tails(self):
        pins = self.pins()
        s = self.blocks["test"][0]
        for attr, value in (("partition", "validation"), ("cfg", replace(Settings(), stride=2)),
                            ("scenario", "changed")):
            with patch.object(s, attr, value, create=True), self.assertRaises(ValueError):
                recent_coverage(self.blocks, **pins)
        with self.assertRaises(ValueError):
            recent_coverage({"holdout": self.blocks["holdout"]}, **pins)
        source = "Tidepool_SAP100"
        val, test = [next(s for s in self.blocks[role] if s.record.dataset == source)
                     for role in ("validation", "test")]
        val.events["bolus"][1][-1] = test.times[0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            recent_coverage(self.blocks, **pins)
        audited = self.pins(audited_tails={source: 1})
        self.assertEqual(recent_coverage(self.blocks, **audited).role, "holdout")


if __name__ == "__main__":
    unittest.main()
