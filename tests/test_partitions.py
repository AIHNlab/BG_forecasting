import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data.partitions import assign, temporal_split, HOLDOUT
from data.recordings import Recording


def record(dataset, person, visit="source", root=Path(".")):
    return Recording(dataset, str(person), visit, root / "processed" / (visit+".csv"), None)


class PartitionTests(unittest.TestCase):
    def test_whole_holdouts_and_seeded_people(self):
        group = [record(name, 1) for name in HOLDOUT]
        group.extend(record("Glucobench_Colas", i) for i in range(1, 21))
        group.extend(record("Shanghai_T2DM", i, v) for i in range(2080, 2091) for v in ("a", "b"))
        roles = assign(group)
        self.assertEqual(roles, assign(reversed(group)))
        for r in group:
            if r.dataset in HOLDOUT:
                self.assertEqual(roles[r.key], "holdout")
            elif r.dataset == "Glucobench_Colas":
                self.assertEqual(roles[r.key] == "test", int(r.person) > 18)
            else:
                self.assertEqual(roles[r.key], roles[r.dataset, r.person, "a"])
                self.assertEqual(roles[r.key] == "test", r.person == "2090")

    def test_supplied_source_lists(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for group in ("training", "testing"):
                (root / ("T1DEXI-" + group)).mkdir()
            records = []
            for i in range(3):
                name = str(i) + "_file"
                folder = "T1DEXI-testing" if not i else "T1DEXI-training"
                (root / folder / (name+".csv")).touch()
                records.append(record("T1DEXI", i, name, root))
            self.assertEqual(assign(records)[records[0].key], "test")
            (root / "T1DEXI-training" / "0_file.csv").touch()
            with self.assertRaises(ValueError):
                assign(records)

    def test_temporal(self):
        for name, periods in [("Ohio2020", ["training", "testing"]),
                              ("Tidepool_SAP100", ["train", "test"])]:
            records = [record(name, 1, v) for v in periods]
            self.assertEqual(list(assign(records).values()), ["temporal", "test"])
            with self.assertRaises(ValueError):
                assign(records[:1])
        for days in (20, 200):
            ts = pd.date_range("2020-01-01", periods=days*24+1, freq="h")
            frame = pd.DataFrame(dict(timestamp=ts, available_at=ts, cbg=110.))
            frame.loc[1, "available_at"] = ts[-1]
            frame.loc[1, "cbg"] = np.nan
            train, val = temporal_split(frame)
            self.assertEqual(len(val), max(10, days//10)*24)
            self.assertLess(train.available_at.max(), val.timestamp.min())
            self.assertNotIn(1, train.index)
            with self.assertRaises(ValueError):
                temporal_split(frame.iloc[:20])
