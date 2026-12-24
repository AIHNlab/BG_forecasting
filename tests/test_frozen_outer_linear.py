"""Synthetic CPU-only comparisons against the original streaming evaluator."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.native_data import DEVELOPMENT
from trainers.frozen_linear import freeze_linear, load_linear
from trainers.frozen_outer_linear import predict_frozen_outer_linear
from trainers.linear_batches import glucose_batches
from trainers.native_linear import Linear
from trainers.native_run import input_digest
from trainers.outer_family import outer_support_pin
from trainers.outer_predict import _evaluate, _predict_linear
from trainers.verified_validation import _scaler

if __package__:
    from .test_outer_family import adapter
else:
    from test_outer_family import adapter


class FrozenLinearPointsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.npz"
        self.rows = adapter("test")
        synthetic = Linear.__new__(Linear)
        synthetic.cfg = self.rows.settings
        synthetic.stats = self.rows.data.stats.state()
        rng = np.random.default_rng(42)
        synthetic.weights = {k: rng.normal(size=(25, 24)) for k in ["global", *sorted(DEVELOPMENT)]}
        synthetic.weights["AI4Food"][:, np.arange(24) % 3 != 2] = np.nan
        meta = dict(cohorts=DEVELOPMENT, split="a"*64, inputs="b"*64, source="c"*64)
        self.pin = freeze_linear(self.path, synthetic, **meta)
        self.model = load_linear(self.path, expected_sha256=self.pin, cfg=synthetic.cfg,
                                 stats=synthetic.stats, **meta)

    def options(self, rows):
        return dict(purpose="outer_frozen", partition=rows.partition, source="global",
                    batch_size=13, artifact_sha256=self.pin, split="a"*64, inputs="b"*64,
                    fit_source="c"*64, scaler_sha256=_scaler(rows.data.stats),
                    outer_inputs=input_digest(rows.data),
                    support_sha256=outer_support_pin(rows, partition=rows.partition))

    def test_full_order_identity_no_default_retention(self):
        for rows in (self.rows, adapter("holdout")):
            kw = self.options(rows)
            for source in ("global", "local", "persistence"):
                kw["source"] = source
                if source == "local" and rows.partition == "holdout":
                    with self.assertRaises(ValueError):
                        predict_frozen_outer_linear(self.path, rows, **kw)
                    continue
                captured = []

                def observe(data, pairs):
                    def stream():
                        for batch, y in pairs:
                            captured.append(y.numpy()[:, [5, 11, 23]])
                            yield batch, y
                    return _evaluate(data, stream())

                with patch("trainers.outer_predict._evaluate", side_effect=observe):
                    old = _predict_linear(self.model, rows, source=source, batch_size=13)
                self.assertIsNone(old.predictions)
                with patch("trainers.outer_predict.glucose_batches", wraps=glucose_batches) as batches:
                    out = predict_frozen_outer_linear(self.path, rows, **kw)
                self.assertEqual(batches.call_count, 1)
                self.assertEqual(out.report, old.report)
                self.assertEqual(out.participants, tuple(old.participants))
                self.assertEqual(out.binding.minutes, (30, 60, 120))
                self.assertEqual(out.predictions.shape, (len(rows), 3))
                self.assertEqual(out.predictions.dtype,
                                 np.float32 if source == "persistence" else np.float64)
                self.assertFalse(out.predictions.flags.writeable)
                self.assertTrue(np.isfinite(out.predictions).all())
                self.assertEqual(out.predictions.tobytes(), np.concatenate(captured).tobytes())
                out.reverify(out.prediction_sha256)

    def test_independent_guards_and_replay(self):
        kw = self.options(self.rows)
        for key in ("artifact_sha256", "split", "inputs", "fit_source", "scaler_sha256",
                    "outer_inputs", "support_sha256"):
            with self.assertRaises(ValueError):
                predict_frozen_outer_linear(self.path, self.rows, **(kw | {key: "e"*64}))
        for bad in (dict(partition="holdout"), dict(purpose="validation"), dict(batch_size=True)):
            with self.assertRaises(ValueError):
                predict_frozen_outer_linear(self.path, self.rows, **(kw | bad))
        with self.assertRaises(ValueError):
            predict_frozen_outer_linear(self.path, adapter("test", reverse=True), **kw)
        with self.assertRaises(ValueError):
            _predict_linear(self.model, self.rows, source="global", retain=1)
        out = predict_frozen_outer_linear(self.path, self.rows, **kw)
        pin = out.prediction_sha256
        altered = out.predictions.copy()
        altered[-1, -1] += 1
        altered.flags.writeable = False
        with self.assertRaises(ValueError):
            replace(out, predictions=altered).reverify(pin)
        for change in (dict(batch_size=14), dict(source="local"), dict(partition="holdout"),
                       dict(support_sha256="e"*64), dict(outer_inputs="e"*64)):
            with self.assertRaises(ValueError):
                replace(out, binding=replace(out.binding, **change)).reverify(pin)
        self.path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            predict_frozen_outer_linear(self.path, self.rows, **kw)

    def test_incorrect_order(self):
        batches = list(glucose_batches(self.rows.data, 13, with_origins=True))
        batches[0], batches[1] = batches[1], batches[0]
        with patch("trainers.outer_predict.glucose_batches", return_value=batches):
            with self.assertRaises(ValueError):
                _predict_linear(self.model, self.rows, source="global", batch_size=13, retain=True)
