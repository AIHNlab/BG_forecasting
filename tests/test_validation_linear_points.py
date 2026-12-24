"""Generated CPU validation windows and private synthetic linear artifact."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.native_data import DEVELOPMENT, datasets
from trainers.frozen_linear import freeze_linear, reference_batches, reference_stats
from trainers.native_linear import Linear
from trainers.native_run import input_digest
from trainers.validation_linear_points import predict_validation_linear
from trainers.validation_perturbations import validation_view
from trainers.verified_validation import VerifiedValidation, _validation_digest

if __package__:
    from .test_verified_validation import generated
else:
    from test_verified_validation import generated


class ValidationLinearTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "linear.npz"
        data = datasets({role: [generated(role, c) for c in sorted(DEVELOPMENT)]
                         for role in ("train", "validation")})
        self.train, self.val = data["train"], data["validation"]
        inputs = input_digest(self.train, self.val)
        digest = _validation_digest(self.val)
        self.verified = VerifiedValidation(self.val, inputs, inputs, digest)
        self.model = Linear(self.train)
        split, source = "a"*64, "b"*64
        pin = freeze_linear(self.path, self.model, cohorts=DEVELOPMENT, split=split,
                            inputs=inputs, source=source)
        self.kw = dict(source="global", split=split, inputs=inputs, fit_source=source,
                       artifact_sha256=pin, validation_digest=digest, batch_size=17)

    def run_points(self, **changes):
        return predict_validation_linear(self.path, self.verified, **(self.kw | changes))

    def test_exact_references_and_native_metrics(self):
        self.assertTrue(np.isnan(self.model.weights["AI4Food"][:, 0]).all())
        expected = self.model.evaluate(self.val, batch_size=17)
        for source in ("global", "local", "persistence"):
            with patch.object(Linear, "__init__", side_effect=AssertionError):
                out = self.run_points(source=source)
            self.assertEqual(out.minutes, (30, 60, 120))
            self.assertEqual(out.predictions.shape, (len(self.val), 3))
            self.assertFalse(out.predictions.flags.writeable)
            self.assertTrue(np.isfinite(out.predictions).all())
            self.assertEqual(out.report, expected[source])
            kw = dict(source=source, batch_size=17)
            self.assertEqual(out.participants, tuple(reference_stats(self.model, self.val, **kw)))
            full = torch.cat([p for _, p in reference_batches(self.model, self.val, **kw)])
            np.testing.assert_array_equal(out.predictions, full[:, [5, 11, 23]].numpy())

    def test_pins_and_validation_only(self):
        for field in ("artifact_sha256", "validation_digest", "split", "inputs", "fit_source"):
            with self.assertRaises(ValueError):
                self.run_points(**{field: "e"*64})
        for changes in (dict(source="unknown"), dict(batch_size=True), dict(batch_size=0)):
            with self.assertRaises(ValueError):
                self.run_points(**changes)
        for data in (self.train, validation_view(self.val, "no_events")):
            with self.assertRaises(ValueError):
                predict_validation_linear(self.path, replace(self.verified, validation=data), **self.kw)
        for role in ("test", "holdout"):
            with patch.object(self.val, "partition", role), self.assertRaises(ValueError):
                self.run_points()
        with patch.object(self.val, "_chronos_sample", True, create=True), self.assertRaises(ValueError):
            self.run_points()
        self.val.series[0].values[0] += 1
        with self.assertRaises(ValueError):
            self.run_points()

    def test_order_completeness_and_finite_horizons(self):
        for fault in ("order", "missing", "nonfinite"):
            pairs = list(reference_batches(self.model, self.val, source="global", batch_size=17))
            if fault == "order":
                pairs[0], pairs[1] = pairs[1], pairs[0]
            elif fault == "missing":
                pairs.pop()
            else:
                pairs[-1][1][-1, 23] = float("nan")
            with patch("trainers.validation_linear_points.reference_batches", return_value=pairs):
                with self.assertRaises(ValueError):
                    self.run_points()
