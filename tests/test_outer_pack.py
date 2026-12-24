"""Synthetic, all-source checks without raw reads, model loading or fitting."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data.windows import Series, Settings
from pipeline.native_data import datasets
from pipeline.native_pack import _arrays, read_pack, write_pack
from pipeline.outer_manifest import outer_manifest, verify_outer
from pipeline.outer_pack import read_outer_pack, write_outer_pack
from trainers.native_run import input_digest
from trainers.outer_chronos import outer_sample
from trainers.outer_forecasts import _OuterRows

if __package__:
    from .test_outer_manifest import synthetic
else:
    from test_outer_manifest import synthetic


def fixture():
    blocks, split = synthetic()

    def find(role, source):
        return next(s for s in blocks[role] if s.record.dataset == source)

    name = "Ohio2018"
    find("validation", name).events["bolus"][1][-1] = find("test", name).times[0]
    find("test", "Ohio2020").tz = None
    find("test", "AI4Food").tz = pd.Timestamp(0, tz="UTC+05:30").tz
    # A delayed pre-CGM event changes padding only when released. Cross DST
    # with a jittered target, late metadata, a channel gap and a CGM conflict.
    s = find("test", "T1DEXI")
    t = pd.date_range("2020-03-29", periods=245, freq="5min", tz="Europe/Zurich")
    df = pd.DataFrame(dict(timestamp=t, available_at=t, cbg=105. + np.arange(len(t)) % 10,
                           bolus=np.nan, carbInput=np.nan, bolus_gap=False))
    df.loc[0, ["cbg", "bolus", "available_at"]] = [np.nan, 1.5, t[28]]
    df.loc[15, ["bolus", "carbInput"]] = [2., 30.]
    df.loc[21, "bolus_gap"] = True
    df.loc[30, ["timestamp", "available_at"]] = t[30] + pd.Timedelta(seconds=51, nanoseconds=7)
    df.loc[31, "cbg"] = np.nextafter(110., 111.)
    df = pd.concat([df, df.loc[[120]].assign(cbg=220.)], ignore_index=True)
    clinical = replace(s.record.clinical, delivery="pump", automated=True, sex="female",
                       bmi=21.5, available_at=t[28] + pd.Timedelta(nanoseconds=1))
    record = replace(s.record, path=Path("/omitted-fixture-path"), clinical=clinical)
    group = blocks["test"]
    group[group.index(s)] = Series(record, "test", df, Settings())
    for group in blocks.values():
        group.reverse()
    return blocks, split, {name: 1}


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


class OuterPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / "outer.npz"
        cls.blocks, cls.split, cls.tails = fixture()
        cls.manifest = outer_manifest(cls.blocks, split=cls.split, audited_tails=cls.tails)
        cls.options = dict(expected_split=cls.split, audited_tails=cls.tails,
                           expected_content_sha256=cls.manifest.content_sha256)
        cls.archive = write_outer_pack(cls.blocks, cls.path, **cls.options)

    def read(self, **changes):
        pins = dict(self.options, expected_archive_sha256=self.archive)
        return read_outer_pack(self.path, **(pins | changes))

    def test_unfiltered_identity_and_no_raw_paths(self):
        self.assertEqual(pin(self.path), self.archive)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with ZipFile(self.path) as z:
            self.assertNotIn("header.npy", z.namelist())
            self.assertNotIn(b"omitted-fixture-path", z.read("outer_v1.npy"))
        with patch("data.recordings.Recording.read", side_effect=AssertionError):
            restored = self.read()
        self.assertEqual(outer_manifest(restored, split=self.split, audited_tails=self.tails),
                         self.manifest)
        self.assertTrue(any(not len(s.origins) for s in restored["holdout"]))
        for role, group in self.blocks.items():
            for a, b in zip(group, restored[role], strict=True):
                self.assertEqual(replace(a.record, path=Path()), b.record)
                self.assertEqual((str(a.tz), a.conflicts), (str(b.tz), b.conflicts))
                for (k, x), (j, y) in zip(_arrays(a), _arrays(b), strict=True):
                    self.assertEqual((k, x.dtype, x.tobytes()), (j, y.dtype, y.tobytes()))
                    self.assertFalse(y.flags.writeable)

    def test_canonical_windows_and_chronos_binding(self):
        frozen = dict(mean=[110., 1., 10.], scale=[10., 1., 2.], count=[120, 6, 4], tokens=["type1"])
        scaler = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        restored = self.read()
        for role in ("test", "holdout"):
            opts = dict(self.options, role=role, split=self.split, frozen=frozen, scaler_sha256=scaler)
            with patch("data.windows.TrainingStats.__init__", side_effect=AssertionError):
                before, after = (verify_outer(b, **opts) for b in (self.blocks, restored))
            digest = input_digest(before)
            self.assertEqual(digest, input_digest(after))
            metadata = dict(partition=role, settings=Settings(),
                            expected_visits=[s.record.key for s in before.series],
                            expected_cohorts={s.cohort for s in before.series})
            samples = [outer_sample(_OuterRows(d, **metadata), expected_inputs=digest)
                       for d in (before, after)]
            self.assertEqual(samples[0].indices, samples[1].indices)
            self.assertEqual(samples[0].binding, samples[1].binding)
            self.assertEqual(len(before), len(after))
            for index in range(len(before)):
                np.testing.assert_equal(before[index], after[index])
            if role == "test":
                i = next(i for i, s in enumerate(after.series) if s.record.dataset == "T1DEXI")
                a = int(after.ends[i] - len(after.series[i].origins))
                self.assertEqual(after.series[i].conflicts, 1)
                self.assertEqual(after[a]["offsets"][5], 51.)
                self.assertEqual(after[a + 4]["metadata"]["age"], -1.)
                self.assertEqual(after[a + 5]["metadata"]["age"], 30.)
                self.assertEqual(after[a]["padding"].sum() - after[a + 4]["padding"].sum(), 5)

    def test_independent_pins_and_audit(self):
        bad = "b" * 64
        other = self.path.with_name("rejected.npz")
        for change in (dict(expected_split=bad), dict(expected_content_sha256=bad),
                       dict(audited_tails=None), dict(audited_tails={"Ohio2018": 2})):
            with self.assertRaises(ValueError):
                write_outer_pack(self.blocks, other, **(self.options | change))
            self.assertFalse(other.exists())
            with self.assertRaises(ValueError):
                self.read(**change)
        with patch("pipeline.outer_pack.ZipFile", side_effect=AssertionError):
            for wrong in (bad, None, self.manifest.content_sha256):
                with self.assertRaises(ValueError):
                    self.read(expected_archive_sha256=wrong)
        filtered = dict(self.blocks, holdout=[s for s in self.blocks["holdout"] if len(s.origins)])
        with self.assertRaises(ValueError):
            write_outer_pack(filtered, other, **self.options)

    def test_corruption_and_rehashed_member_change(self):
        other = self.path.with_name("changed.npz")
        other.write_bytes(self.path.read_bytes()[:-40])
        with self.assertRaises(ValueError):
            read_outer_pack(other, expected_archive_sha256=self.archive, **self.options)
        with ZipFile(self.path) as src, ZipFile(other, "w") as dst:
            for name in src.namelist():
                payload = src.read(name)
                if name == "test_0_values.npy":
                    values = np.load(BytesIO(payload), allow_pickle=False)
                    values[0] = np.nextafter(values[0], np.inf)
                    buf = BytesIO()
                    np.save(buf, values, allow_pickle=False)
                    payload = buf.getvalue()
                dst.writestr(name, payload)
        with self.assertRaises(ValueError):
            read_outer_pack(other, expected_archive_sha256=pin(other), **self.options)
        other.write_bytes(self.path.read_bytes())
        with ZipFile(other, "a") as z:
            z.writestr("extra.npy", b"unexpected")
        with self.assertRaises(ValueError):
            read_outer_pack(other, expected_archive_sha256=pin(other), **self.options)

    def test_object_array_rejected_without_deserialization(self):
        other = self.path.with_name("object.npz")
        buf = BytesIO()
        np.lib.format.write_array_header_1_0(buf, dict(descr="|O", fortran_order=False, shape=(1,)))
        with ZipFile(other, "w") as z:
            z.writestr("outer_v1.npy", buf.getvalue())
        with self.assertRaisesRegex(ValueError, "allow_pickle=False"):
            read_outer_pack(other, expected_archive_sha256=pin(other), **self.options)

    def test_development_separation(self):
        other = self.path.with_name("development.npz")
        write_pack({r: self.blocks[r] for r in ("train", "validation")}, self.split, other)
        with self.assertRaises(ValueError):
            read_outer_pack(other, expected_archive_sha256=pin(other), **self.options)
        with self.assertRaises(ValueError):
            read_pack(self.path, self.split)
        with self.assertRaises(ValueError):
            datasets(self.read())

    def test_exclusive_private_publication_and_symlinks(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            other = directory / "copy.npz"
            with patch("pipeline.outer_pack._put", side_effect=OSError), self.assertRaises(OSError):
                write_outer_pack(self.blocks, other, **self.options)
            self.assertFalse(list(directory.iterdir()))
            directory.chmod(0o755)
            with self.assertRaises(ValueError):
                write_outer_pack(self.blocks, other, **self.options)
            directory.chmod(0o700)
            other.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                write_outer_pack(self.blocks, other, **self.options)
            self.assertEqual(other.read_bytes(), b"keep")
            link = directory / "link"
            link.symlink_to(self.path)
            with self.assertRaises(OSError):
                read_outer_pack(link, expected_archive_sha256=self.archive, **self.options)
            parent = directory / "alias"
            parent.symlink_to(directory)
            with self.assertRaises(OSError):
                write_outer_pack(self.blocks, parent / "new", **self.options)
