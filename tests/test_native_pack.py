from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, STEP
from pipeline.native_data import datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.native import _check_separation

DIGEST = "a" * 64


def series(role, day, person="secret-person", dataset="Ohio2018", visit="secret-visit"):
    c = Clinical("secret-source", "type1", True, "pump", False, "female", 27., 21.)
    r = Recording(dataset, person, visit, Path("/secret-folder"), c)
    times = pd.date_range("2023-01-01", periods=90, tz="UTC", freq="5min") + pd.Timedelta(days=day)
    df = pd.DataFrame(dict(timestamp=times, available_at=times, cbg=100. + np.arange(90),
                           bolus=np.nan, carbInput=np.nan, bolus_gap=False))
    df.loc[0, ["cbg", "bolus", "available_at"]] = [np.nan, 1.5, times[3]]
    df.loc[10, "carbInput"] = 25.
    df.loc[12, "bolus_gap"] = True
    df.loc[20, "bolus"] = 2.
    return Series(r, role, df, Settings())


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "portable.npz"
        self.blocks = dict(train=[series("train", 0), series("train", 1, visit="secret-two"),
                                  series("train", 2, dataset="Ohio2020"),
                                  series("train", 3, "secret-other", "Ohio2020")],
                           validation=[series("validation", 5)])

    def test_temporal_round_trip(self):
        write_pack(self.blocks, DIGEST, self.path)
        restored = read_pack(self.path, DIGEST)
        train = restored["train"]
        self.assertEqual([s.record.person for s in train], ["p0", "p0", "p0", "p1"])
        self.assertNotEqual(train[0].record.visit, train[1].record.visit)
        self.assertEqual(train[2].times[0], 2 * 288 * STEP)
        self.assertEqual(train[3].times[0], 0)
        self.assertEqual(train[0].start.tolist(), [0, -STEP])
        self.assertEqual(train[0].starts.tolist(), [2 * STEP])
        val = restored["validation"][0]
        self.assertEqual(val.record.person, train[0].record.person)
        self.assertEqual(val.times[0] - train[0].times[0], 5 * 288 * STEP)
        before, after = datasets(self.blocks), datasets(restored)
        _check_separation(after["train"], after["validation"])
        for role, windows in before.items():
            self.assertEqual(len(windows), len(after[role]))
            for index in (0, 23, len(windows)-1):
                x, y = windows[index], after[role][index]
                for field in x.keys() - {"person", "visit", "origin"}:
                    np.testing.assert_equal(x[field], y[field], err_msg=field)
        self.assertTrue(after["train"][0]["masked"].any() or after["train"][23]["masked"].any())
        for old, new in zip(self.blocks["train"], train):
            self.assertIsNone(new.tz)
            np.testing.assert_array_equal(new.gaps["bolus"] - new.times[0],
                                          old.gaps["bolus"] - old.times[0])
        with np.load(self.path, allow_pickle=False) as pack:
            for key in pack.files:
                self.assertNotIn("secret", key)
                self.assertNotIn(b"secret", pack[key].tobytes())
                self.assertFalse(pack[key].dtype.hasobject)
            self.assertNotIn(b"2023-", pack["header"].tobytes())

    def test_reject_private_or_invalid_inputs(self):
        s = self.blocks["train"][0]
        r = s.record
        for change in [dict(dataset="Shanghai_T1DM"), dict(dataset="unknown"),
                       dict(clinical=replace(r.clinical, sex="secret")),
                       dict(clinical=replace(r.clinical, available_at=pd.Timestamp("2023-01-01")))]:
            s.record = replace(r, **change)
            with self.assertRaises(ValueError):
                write_pack(self.blocks, DIGEST, self.path)
        s.record = r
        for role in ("test", "holdout"):
            with self.assertRaises(ValueError):
                write_pack({**self.blocks, role: []}, DIGEST, self.path)
            s.partition = role
            with self.assertRaises(ValueError):
                write_pack(self.blocks, DIGEST, self.path)
        s.partition = "train"
        s.cfg = Settings(seed=1)
        with self.assertRaises(ValueError):
            write_pack(self.blocks, DIGEST, self.path)
        self.assertFalse(self.path.exists())

    def test_overlap_and_test_period_rejected(self):
        self.blocks["validation"] = [series("validation", 1)]
        with self.assertRaises(ValueError):
            write_pack(self.blocks, DIGEST, self.path)
        self.blocks["validation"] = [series("validation", 5, visit="testing")]
        with self.assertRaises(ValueError):
            write_pack(self.blocks, DIGEST, self.path)

    def test_reproducible_and_exclusive(self):
        second = self.path.with_name("second.npz")
        for path in (self.path, second):
            write_pack(self.blocks, DIGEST, path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.path.read_bytes(), second.read_bytes())
        with self.assertRaises(FileExistsError):
            write_pack(self.blocks, DIGEST, self.path)

    def test_wrong_digest_and_extra_members(self):
        write_pack(self.blocks, DIGEST, self.path)
        with self.assertRaises(ValueError):
            read_pack(self.path, "b" * 64)
        with ZipFile(self.path, "a") as z:
            z.writestr("extra.npy", b"unexpected")
        with self.assertRaises(ValueError):
            read_pack(self.path, DIGEST)

    def test_reject_altered_header(self):
        write_pack(self.blocks, DIGEST, self.path)
        with np.load(self.path, allow_pickle=False) as data:
            fields = dict(data)
        for key, value in ((0, "test"), (1, "Glucobench_Broll"), (4, {"unknown": 0})):
            header = json.loads(fields["header"].tobytes())
            header["rows"][0][key] = value
            raw = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
            np.savez(self.path, **{**fields, "header": raw})
            with self.assertRaises(ValueError):
                read_pack(self.path, DIGEST)
