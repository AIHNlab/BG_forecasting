"""Generated outer forecast artifacts only."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import test_frozen_outer_linear as linear
import test_frozen_outer_points as neural
import test_verified_forecasts as family
from trainers import point_store as store


class PointStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = family.LockedForecastTests()
        cls.case.setUpClass()
        cls.base = cls.case.data["test"].points["primary"]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "points"

    def save(self, point):
        digest = store.save_points(self.path, point)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(digest, sha256(self.path.read_bytes()).hexdigest())
        return dict(expected_artifact_sha256=digest,
                    expected_prediction_sha256=point.prediction_sha256)

    def roundtrip(self, point):
        pins = self.save(point)
        loaded = store.load_points(self.path, **pins)
        self.path.unlink()
        self.assertIs(type(loaded), type(point))
        self.assertEqual(loaded.report, point.report)
        self.assertEqual(loaded.binding, point.binding)
        self.assertEqual(loaded.participants, point.participants)
        self.assertIs(type(loaded.participants), tuple)
        self.assertEqual(loaded.predictions.dtype, point.predictions.dtype)
        self.assertEqual(loaded.predictions.tobytes(), point.predictions.tobytes())
        self.assertTrue(loaded.predictions.flags.c_contiguous)
        with self.assertRaises(ValueError):
            loaded.predictions.flags.writeable = True
        loaded.reverify(point.prediction_sha256)
        return loaded

    def test_producers_and_tails(self):
        snapshot, verified, rows, options = neural.fixture(self.root)
        size = len(rows) - 1
        point = neural.predict_frozen_points(snapshot, verified, rows, batch_size=size, **options)
        self.roundtrip(point)
        fixture = linear.FrozenLinearPointsTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        for source in ("global", "local", "persistence"):
            kw = dict(fixture.options(fixture.rows), source=source, batch_size=13)
            point = linear.predict_frozen_outer_linear(fixture.path, fixture.rows, **kw)
            self.roundtrip(point)

    def test_recount_complete_family(self):
        restored = {}
        for partition, pop in self.case.data.items():
            points = {key: self.roundtrip(p) for key, p in pop.points.items()}
            restored[partition] = replace(pop, points=points)
        result = self.case.call(**restored)
        self.assertEqual(result["family"]["family_size"], 9)
        self.assertEqual(result, self.case.call())

    def test_report_types_and_summary_pin(self):
        report = {30: (None, [], {}, -0., True), "30": [1.0000000000000002, 0]}
        restored = self.roundtrip(replace(self.base, report=report))
        self.assertTrue(np.signbit(restored.report[30][3]))
        self.assertIs(type(restored.report[30][4]), bool)
        pins = self.save(self.base)
        self.path.unlink()
        changed = self.save(replace(self.base, report=report))
        self.assertEqual(changed["expected_prediction_sha256"], pins["expected_prediction_sha256"])
        with self.assertRaises(ValueError):
            store.load_points(self.path, **pins)
        self.path.unlink()
        first, *rest = self.base.participants
        self.save(replace(self.base, participants=(replace(first, count=first.count+1), *rest)))
        with self.assertRaises(ValueError):
            store.load_points(self.path, **pins)

    def test_exclusive_private_and_independent_pins(self):
        pins = self.save(self.base)
        other = self.case.data["holdout"].points["matched"]
        with self.assertRaises(FileExistsError):
            store.save_points(self.path, other)
        store.load_points(self.path, **pins)
        for change in (dict(expected_prediction_sha256=other.prediction_sha256),
                       dict(expected_artifact_sha256="0"*64)):
            with self.assertRaises(ValueError):
                store.load_points(self.path, **(pins | change))
        link = self.root / "link"
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            store.load_points(link, **pins)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            store.load_points(self.path, **pins)
        os.mkfifo(self.root / "fifo", 0o600)
        with self.assertRaises(ValueError):
            store.load_points(self.root / "fifo", **pins)

    def test_bad_records_and_arrays(self):
        p = self.base
        wrong = p.predictions.copy()
        wrong[0, 0] += 1
        for array in (wrong, wrong[:, :-1], wrong.astype("f8"), np.asfortranarray(p.predictions)):
            array.flags.writeable = False
            with self.assertRaises(ValueError):
                store.save_points(self.path, replace(p, predictions=array))
        for bad in (dict(report={1: float("nan")}), dict(report={True: 1}),
                    dict(predictions=p.predictions.copy()), dict(participants=list(p.participants)),
                    dict(participants=(replace(p.participants[0], count=True),)),
                    dict(binding=replace(p.binding, batch_size=True))):
            with self.assertRaises(ValueError):
                store.save_points(self.path, replace(p, **bad))
        self.assertFalse(self.path.exists())

    def test_malformed_even_with_new_artifact_digest(self):
        pins = self.save(self.base)
        raw = self.path.read_bytes()
        prefix = store._PREFIX
        magic, size = prefix.unpack_from(raw)
        meta = raw[prefix.size:prefix.size+size]
        values = raw[prefix.size+size:]
        state = json.loads(meta)
        state["participants"][0]["count"] = True
        corrupt = json.dumps(state, separators=(",", ":"), sort_keys=True).encode()
        for bad in (raw[:5], raw[:-1], raw+b"x", raw[:-1]+bytes([raw[-1]^1]),
                    prefix.pack(magic, store._MAX_HEADER+1),
                    prefix.pack(magic, len(corrupt))+corrupt+values,
                    prefix.pack(magic, size+1)+meta+b" "+values):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError) as caught:
                store.load_points(self.path, **dict(pins, expected_artifact_sha256=sha256(bad).hexdigest()))
            self.assertNotIn(self.base.participants[0].participant, str(caught.exception))
