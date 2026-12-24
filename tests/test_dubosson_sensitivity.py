"""Generated tables and all-source synthetic blocks only."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.recordings import inventory
from data.windows import Series, Settings
from pipeline.dubosson_sensitivity import sensitivity_manifest, sensitivity_rows
from pipeline.native_data import read_groups
from pipeline.outer_manifest import _boundaries, outer_manifest, verify_outer
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows

if __package__:
    from .test_outer_manifest import synthetic
else:
    from test_outer_manifest import synthetic


NAME = "Glucobench_Dubosson"


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "Glucobench" / "dubosson.csv"
        self.path.parent.mkdir()
        # Synthetic keys deliberately sort differently as numbers and strings.
        self.short = ("8401", "725.0")
        self.kept = ("460", "3100", "230", "2700", "580", "1020", "630")
        sizes = (4, 6, 8, 60, 60, 60, 60, 60, 60)
        parts = [pd.DataFrame(dict(id=key, time=pd.date_range("2024", periods=n, freq="5min"),
                                   gl=100. + np.arange(n)))
                 for key, n in zip(self.short + self.kept, sizes)]
        table = pd.concat(parts, ignore_index=True)
        self.table = pd.concat([table, table.iloc[[0]], table.iloc[[1]].assign(gl=700.),
                                table.iloc[[2]].assign(gl=-1.)], ignore_index=True)
        self.table.to_csv(self.path, index=False)
        self.blocks, _ = synthetic()
        records = inventory(self.root, [NAME])
        group = [s for s in self.blocks["holdout"] if s.record.dataset != NAME]
        group.extend(Series(r, "holdout", df, Settings()) for r, df in read_groups(records.values()))
        self.blocks["holdout"] = group
        split = _boundaries([s for series in self.blocks.values() for s in series], {})
        content = outer_manifest(self.blocks, split=split).content_sha256
        frozen = dict(mean=[110., 1., 10.], scale=[10., 1., 2.], count=[120, 6, 4], tokens=["type1"])
        scaler = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        self.kw = dict(split=split, expected_split=split, expected_content_sha256=content,
                       frozen=frozen, scaler_sha256=scaler)
        primary = verify_outer(self.blocks, role="holdout", **self.kw)
        self.kw["primary_inputs"] = input_digest(primary)

    def manifest(self, **changes):
        return sensitivity_manifest(self.root, self.blocks, **(self.kw | changes))

    def rows(self, report, **changes):
        pins = dict(sensitivity_content_sha256=report.content_sha256,
                    sensitivity_inputs=report.ordered_inputs)
        return sensitivity_rows(self.root, self.blocks, **(self.kw | pins | changes))

    def test_isolated_and_frozen(self):
        with patch("data.windows.TrainingStats.__init__", side_effect=AssertionError):
            report = self.manifest()
            rows = self.rows(report)
        self.assertEqual(report.total["people"], 9)
        self.assertEqual(report.total["eligible_people"], 6)
        self.assertEqual(report.retained["zero_origins"], 1)
        self.assertEqual(report.added["zero_origins"], 2)
        self.assertEqual(report.added["conflicts"], 1)
        self.assertEqual(report.added["measured"], 9)
        self.assertEqual(report.source_sha256, sha256(self.path.read_bytes()).hexdigest())
        self.assertIs(type(rows), _OuterRows)
        self.assertEqual(rows.cohorts, {NAME})
        self.assertEqual(rows.partition, "holdout")
        self.assertEqual(rows.data.stats.state(), self.kw["frozen"])
        self.assertEqual(input_digest(rows.data), report.ordered_inputs)
        self.assertEqual(len(rows), report.total["origins"])
        self.assertEqual(len(inventory(self.root, [NAME])), 7)
        self.assertEqual(self.manifest(), report)
        self.assertNotIn(report.content_sha256, repr(report))

    def test_primary_and_sensitivity_guards(self):
        report = self.manifest()
        for field in ("primary_inputs", "expected_split", "expected_content_sha256", "scaler_sha256"):
            with self.assertRaises(ValueError):
                self.manifest(**{field: "0"*64})
        for field in ("sensitivity_inputs", "sensitivity_content_sha256"):
            with self.assertRaises(ValueError):
                self.rows(report, **{field: "0"*64})
        self.table.loc[self.table.id == self.short[1], "gl"] += 1
        self.table.to_csv(self.path, index=False)
        self.assertEqual(self.manifest().ordered_inputs, report.ordered_inputs)
        with self.assertRaises(ValueError):
            self.rows(report)

    def test_retained_short_and_eligible_records_and_membership(self):
        for key in self.kept[:2]:
            table = self.table.copy()
            table.loc[table.id == key, "gl"] += 2
            table.to_csv(self.path, index=False)
            with self.assertRaisesRegex(ValueError, "retained input"):
                self.manifest()
        for key in self.short + self.kept:
            self.reject(self.table[self.table.id != key])
        self.reject(pd.concat([self.table, self.table.iloc[[0]].assign(id="6100")]))

    def reject(self, frame):
        frame.to_csv(self.path, index=False)
        with self.assertRaises(ValueError):
            inventory(self.root, [NAME])
        with self.assertRaises(ValueError):
            self.manifest()

    def test_raw_counts_order_and_boundary(self):
        def check(frame):
            frame.to_csv(self.path, index=False)
            self.assertEqual([r.person for r in inventory(self.root, [NAME]).values()],
                             sorted(self.kept))

        check(self.table.iloc[::-1])
        # The first group has seven raw rows but only three usable readings.
        duplicate = self.table.iloc[[0]]
        self.reject(pd.concat([self.table, duplicate]))  # eight rows at the boundary
        second = self.table[self.table.id == self.short[1]].iloc[[0]]
        check(pd.concat([self.table, second]))  # tie inside the excluded pair
        self.assertEqual(self.manifest().added["people"], 2)
        changed = pd.concat([self.table, duplicate, duplicate])
        changed.to_csv(self.path, index=False)
        with self.assertRaises(ValueError):
            self.manifest()  # previous primary membership is no longer valid

    def test_invalid_keys(self):
        for bad in (None, " ", "oops", "NaN", "inf", "-88", "47.5", "0", "0725"):
            self.reject(self.table.assign(id=self.table.id.replace({self.short[0]: bad})))
