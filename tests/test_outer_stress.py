"""CPU only, using the synthetic paused checkpoint fixture."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data.windows import Windows
from trainers.frozen_outer_points import predict_frozen_points
from trainers.native import forward
from trainers.native_run import input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_stress import frozen_stress, PairedErrors

if __package__:
    from . import test_frozen_outer_points as fixtures
else:
    import test_frozen_outer_points as fixtures


def call_args(points, kw):
    return dict(purpose="outer_frozen", partition=kw["partition"],
                prediction_sha256=points.prediction_sha256,
                package_sha256=kw["package_sha256"], outer_inputs=kw["outer_inputs"],
                batch_size=16, scenario="no_meals")


class StressTests(unittest.TestCase):
    def test_native_mixed_batches_and_pooled_visits(self):
        generated = fixtures.generated

        def meals(name, role):
            s = generated(name, role)
            times = s.times[[35, 40]]
            s.events["carbInput"] = (times, times, np.array([10., 20.]))
            return s

        with TemporaryDirectory() as tmp, patch.object(fixtures, "generated", meals):
            path, verified, original, kw = fixtures.fixture(Path(tmp))
            series = [original.data.series[0], meals("Ohio2020", "test"), generated("Ohio", "test")]
            series[-1].record = replace(series[-1].record, person="other")
            data = Windows(series, original.data.stats)
            rows = _OuterRows(data, partition="test", settings=data.cfg,
                              expected_cohorts={"Ohio"}, expected_visits=[s.record.key for s in series])
            kw["outer_inputs"] = input_digest(data)
            points = predict_frozen_points(path, verified, rows, batch_size=16, **kw)
            args = call_args(points, kw)
            outputs = []

            def capture(model, batch):
                self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(model.training)
                self.assertTrue((batch["x"][:, :, 2] == -9.).all())
                result = forward(model, batch)
                outputs.append((result[1] * data.stats.scale[0] + data.stats.mean[0]).numpy())
                return result

            with patch("trainers.outer_stress.forward", capture), patch.object(
                    torch.Tensor, "sigmoid", side_effect=AssertionError):
                result = frozen_stress(path, verified, rows, points, **args)
            self.assertEqual([len(v) for v in outputs], [16]*4)
            self.assertEqual((result.origins, result.changed_origins), (81, 30))
            disturbed = np.concatenate(outputs)
            self.assertEqual(len(result.all_rows), 6)
            for key, full in result.all_rows.items():
                cohort, person, minutes = key
                col = minutes // 5 - 1
                sample = []
                for i in range(len(rows)):
                    row = rows[i]
                    y = float(row["future"][col])
                    if row["person"] == person and np.isfinite(y):
                        changed = (row["x"][:, 2] != -9.).any()
                        a = float(points.predictions[i, col])
                        b = float(disturbed[i, col]) if changed else a
                        sample.append((changed, (a-y)**2, (b-y)**2))
                for selected, stats in ((sample, full), ([v for v in sample if v[0]],
                                                           result.changed_rows[key])):
                    self.assertEqual(stats.count, len(selected))
                    self.assertAlmostEqual(stats.original_sse, sum(v[1] for v in selected))
                    self.assertAlmostEqual(stats.disturbed_sse, sum(v[2] for v in selected))
            self.assertEqual(result.changed_rows["Ohio", "test", 120], PairedErrors(0, 0, 0))

    def test_holdout_empty_and_complete_changes(self):
        with TemporaryDirectory() as tmp:
            path, verified, rows, kw = fixtures.fixture(Path(tmp), partition="holdout")
            points = predict_frozen_points(path, verified, rows, batch_size=16, **kw)
            args = call_args(points, kw)
            with patch("trainers.outer_stress.forward", side_effect=AssertionError):
                result = frozen_stress(path, verified, rows, points, **args)
            self.assertEqual(result.changed_origins, 0)
            self.assertTrue(all(s == PairedErrors(0, 0, 0) for s in result.changed_rows.values()))
            args["scenario"] = "cgm_outage_60"
            result = frozen_stress(path, verified, rows, points, **args)
            self.assertEqual(result.changed_origins, len(rows))
            self.assertEqual(result.all_rows, result.changed_rows)
            for s in points.participants:
                pair = result.all_rows[s.cohort, s.participant, s.minutes]
                self.assertEqual(pair.count, s.count)
                self.assertAlmostEqual(pair.original_sse, s.squared_error_sum)

    def test_identity_guards(self):
        with TemporaryDirectory() as tmp:
            path, verified, rows, kw = fixtures.fixture(Path(tmp))
            points = predict_frozen_points(path, verified, rows, batch_size=16, **kw)
            args = call_args(points, kw)
            for change in (dict(purpose="validation"), dict(partition="holdout"),
                           dict(package_sha256="b"*64), dict(prediction_sha256="b"*64),
                           dict(outer_inputs="b"*64), dict(batch_size=True), dict(batch_size=8),
                           dict(device="cuda:0"), dict(scenario="other")):
                with self.assertRaises(ValueError):
                    frozen_stress(path, verified, rows, points, **{**args, **change})
            bad = points.predictions.copy()
            bad[-1, -1] += 1
            bad.flags.writeable = False
            for altered in (replace(points, predictions=bad),
                            replace(points, binding=replace(points.binding, update=1))):
                with self.assertRaises(ValueError):
                    frozen_stress(path, verified, rows, altered, **args)
            with self.assertRaises(ValueError):
                frozen_stress(path, replace(verified, original_inputs="b"*64), rows, points, **args)
            rows.data.series[0].values[0] += 1
            with self.assertRaises(ValueError):
                frozen_stress(path, verified, rows, points, **args)
            rows.data.series[0].values[0] -= 1
            (path/"best.pt").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "snapshot hashes"):
                frozen_stress(path, verified, rows, points, **args)
