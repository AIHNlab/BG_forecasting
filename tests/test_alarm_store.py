"""Generated CPU-only point and probability artifacts."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import test_frozen_outer_neural as toy
from trainers.alarm_store import load_alarm_heads, save_alarm_heads
from trainers.alarm_support import verify_outer_alarms
from trainers.outer_alarms import score_outer_alarms
from trainers.point_store import load_points, save_points
from trainers.verified_forecasts import ForecastPopulation, _recount


class AlarmStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(toy.FrozenOuterTests):
            pass
        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        cls.fixture = Fixture()
        cls.bound = cls.fixture.predict(batch_size=13)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"heads"
        self.prepare(self.bound, self.fixture.rows)

    def prepare(self, bound, rows):
        path = self.path.with_name("points")
        artifact = save_points(path, bound.points)
        self.points = load_points(path, expected_artifact_sha256=artifact,
                                  expected_prediction_sha256=bound.points.prediction_sha256)
        path.unlink()
        kw = self.fixture.kw
        self.options = dict(rows=rows, partition=rows.partition, plan=kw["plan"],
                            binding=kw["binding"], policy_path=kw["policy_path"],
                            expected_policy_sha256=kw["policy_sha256"],
                            expected_prediction_sha256=bound.prediction_sha256,
                            expected_point_sha256=bound.points.prediction_sha256,
                            expected_point_artifact_sha256=artifact)
        self.pin = save_alarm_heads(self.path, bound, **self.options)
        self.assertEqual(sha256(self.path.read_bytes()).hexdigest(), self.pin)

    def load(self, **changes):
        opts = dict(self.options, points=self.points, expected_artifact_sha256=self.pin)
        return load_alarm_heads(self.path, **(opts | changes))

    def check(self, original):
        result = self.load()
        self.assertIs(result.points, self.points)
        self.assertIs(result.output.predictions, result.points.predictions)
        self.assertEqual(result.output.report, original.output.report)
        self.assertEqual(result.output.participants, original.output.participants)
        self.assertEqual(result.binding, original.binding)
        self.assertEqual(result.policy_sha256, original.policy_sha256)
        self.assertEqual(result.prediction_sha256, original.prediction_sha256)
        for name, array in result.output.heads.items():
            self.assertEqual(array.dtype, np.float64)
            self.assertEqual(array.tobytes(), original.output.heads[name].tobytes())
            with self.assertRaises(ValueError):
                array.flags.writeable = True
        rows = self.options["rows"]
        _recount(ForecastPopulation(rows, {"primary": result.points}))
        b = result.binding
        common = dict(groups={"type1", "unknown_diagnosis_type"},
                      cadence=rows.data.series[0].record.cadence, direction=b.direction,
                      expected_prediction_sha256=result.prediction_sha256,
                      expected_policy_sha256=result.policy_sha256)
        scores = score_outer_alarms(
            rows, forecasts=result.output.predictions, **result.output.heads,
            package_sha256=b.package_sha256, checkpoint_sha256=b.checkpoint_sha256,
            selected_update=b.selected_update, split_digest=b.split_digest,
            policy_path=self.options["policy_path"], binding=b, budget=b.budget, **common)
        verify_outer_alarms(rows, scores, partition=rows.partition, expected_cohorts=rows.cohorts, **common)

    def test_real_producer_both_partitions(self):
        self.check(self.bound)
        s = toy.generated("Shanghai_T1DM", "holdout")
        data = toy.Windows([s], self.fixture.verified.validation.stats)
        rows = toy._OuterRows(data, partition="holdout", expected_cohorts={s.cohort},
                              settings=data.cfg, expected_visits=[s.record.key])
        kw = dict(self.fixture.kw, partition="holdout", outer_inputs=toy.input_digest(data), batch_size=13)
        other = toy.predict_frozen_outer(self.fixture.path, self.fixture.verified, rows, **kw)
        with self.assertRaises(ValueError):
            self.load(points=other.points, rows=rows, partition="holdout")
        self.path.unlink()
        self.prepare(other, rows)
        self.check(other)

    def test_identity(self):
        b = self.bound.binding
        rows = deepcopy(self.fixture.rows)
        rows.data.series[0].values[0] += 1.
        changes = [{k: "0"*64} for k in (*self.options, "expected_artifact_sha256")
                   if k.startswith("expected_")]
        changes.extend([dict(partition="holdout"), dict(rows=rows),
                        dict(plan=replace(self.options["plan"], seed=43)),
                        dict(binding=replace(b, direction="high")), dict(policy_path=self.path),
                        dict(binding=replace(b, selected_update=b.selected_update+1)),
                        dict(points=replace(self.points, report={})),
                        dict(points=replace(self.points, participants=self.points.participants[:-1]))])
        wrong = replace(self.points, report={"score": 0.})
        # Even a re-pinned point artifact with unchanged forecast bytes
        # cannot be substituted under the original alarm artifact.
        changes.append(dict(points=wrong, expected_point_artifact_sha256=save_points(
            self.path.with_name("other"), wrong)))
        for change in changes:
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.load(**change)

    def test_private_exclusive_complete(self):
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            save_alarm_heads(self.path, self.bound, **self.options)
        self.load()
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            self.load()
        self.path.chmod(0o600)
        raw = self.path.read_bytes()
        n = len(self.fixture.rows)*8
        swapped = raw[:-2*n]+raw[-n:]+raw[-2*n:-n]
        for bad in (b"", raw[:-1], raw+b"x", raw[1:], swapped,
                    raw[:-8]+np.array([2.], dtype="<f8").tobytes()):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.load(expected_artifact_sha256=sha256(bad).hexdigest())
        source = self.path.with_name("original")
        self.path.rename(source)
        source.write_bytes(raw)
        self.path.symlink_to(source)
        with self.assertRaises(ValueError):
            self.load()

    def test_no_mismatched_output(self):
        self.path.unlink()
        out = self.bound.output
        heads = out.heads
        for edited in (replace(out, predictions=self.points.predictions),
                       replace(out, participants=[]), replace(out, report={}),
                       replace(out, heads=dict(low=heads["high"], high=heads["low"])),
                       replace(out, heads=dict(heads, low=heads["low"].copy())),
                       replace(out, heads=dict(low=heads["low"]))):
            with self.assertRaises(ValueError):
                save_alarm_heads(self.path, replace(self.bound, output=edited), **self.options)
            self.assertFalse(self.path.exists())
