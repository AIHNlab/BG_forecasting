"""Generated CPU fixtures. Compare directly to the ordinary full-grid evaluator."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.frozen_linear import freeze_linear, load_linear
from trainers.native_linear import Linear
from trainers.native_run import input_digest
from trainers.outer_chronos import _Batch, outer_sample
from trainers.outer_chronos_linear import linear_sample, paired_linear_batches
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _evaluate, _predict_linear


def series(dataset, role):
    r = Recording(dataset, "p", "testing" if role == "test" else "v", Path(), Clinical(dataset))
    t = pd.date_range("2022", periods=188, freq=f"{r.cadence}min")
    y = 128. + 20*np.sin(np.arange(len(t))*.22)
    frame = pd.DataFrame(dict(timestamp=t, cbg=y))
    return Series(r, role, frame, Settings(steps=528))


class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = ("Ohio2020", "Ohio2018", "AI4Food")
        parts = [series(k, "train") for k in cls.names]
        cls.stats = TrainingStats(parts)
        train = Windows(parts, cls.stats, augment=True)
        cls.linear = Linear(train)
        meta = dict(cohorts={"Ohio", "AI4Food"}, split="a"*64, inputs="b"*64, source="c"*64)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            cls.pin = freeze_linear(path, cls.linear, **meta)
            cls.model = load_linear(path, expected_sha256=cls.pin, cfg=train.cfg,
                                    stats=cls.stats.state(), **meta)

    def inputs(self, role="test"):
        names = self.names if role == "test" else ("Shanghai_T1DM",)
        parts = [series(k, role) for k in names]
        data = Windows(parts, self.stats)
        rows = _OuterRows(data, partition=role, settings=data.cfg,
                          expected_visits=[s.record.key for s in parts],
                          expected_cohorts={s.cohort for s in parts})
        digest = input_digest(data)
        sample = outer_sample(rows, expected_inputs=digest)
        return rows, sample, dict(expected_inputs=digest, expected_sample_digest=sample.binding,
                                  artifact_sha256=self.pin, batch_size=23)

    def test_exact_full_grid_parity(self):
        self.assertTrue(np.isnan(self.model.weights["AI4Food"][:, 0]).all())
        for role in ("test", "holdout"):
            rows, sample, kw = self.inputs(role)
            if role == "test":
                self.assertFalse(np.all(np.diff(sample.indices) > 0))
                self.assertEqual(len(sample.indices), 256)
            for source in ("global", "persistence", "local"):
                if role == "holdout" and source == "local":
                    with self.assertRaises(ValueError):
                        linear_sample(self.model, rows, sample, source=source, **kw)
                    continue
                captured = []

                def observe(view, pairs):
                    def stream():
                        for batch, pred in pairs:
                            captured.append(pred.numpy()[:, [5, 11, 23]])
                            yield batch, pred
                    return _evaluate(view, stream())

                with patch("trainers.outer_predict._evaluate", side_effect=observe):
                    _predict_linear(self.model, rows, source=source, batch_size=kw["batch_size"])
                expected = np.concatenate(captured)[list(sample.indices)]
                actual = linear_sample(self.model, rows, sample, source=source, **kw)
                self.assertEqual(actual.minutes, (30, 60, 120))
                self.assertFalse(actual.predictions.flags.writeable)
                self.assertEqual(actual.predictions.dtype, expected.dtype)
                self.assertTrue(np.isfinite(actual.predictions).all())
                self.assertEqual(actual.predictions.tobytes(), expected.tobytes())

    def test_checked_stream_and_identity(self):
        rows, sample, kw = self.inputs()
        ref = linear_sample(self.model, rows, sample, source="local", **kw)
        pin = ref.binding
        batches = []
        for start in range(0, len(sample.indices), 19):
            ix = sample.indices[start:start+19]
            grid = torch.arange(24, dtype=torch.float32).expand(len(ix), -1)
            batches.append(_Batch(sample.binding, 512, ix, grid))

        def pairs(reference, stream=batches):
            return list(paired_linear_batches(sample, stream, reference,
                                               expected_binding=pin, history=512))
        output = pairs(ref)
        self.assertEqual(tuple(i for ix, _, _ in output for i in ix), sample.indices)
        np.testing.assert_array_equal(np.concatenate([p for _, _, p in output]), ref.predictions)
        for ix, point, _ in output:
            torch.testing.assert_close(point, torch.tensor([5., 11., 23.]).expand(len(ix), -1))
        for bad in (dict(inputs="a"*64), dict(source="persistence"), dict(minutes=(120, 60, 30)),
                    dict(sample_digest="a"*64), dict(artifact_sha256="d"*64),
                    dict(predictions=ref.predictions[::-1])):
            with self.assertRaises(ValueError):
                pairs(replace(ref, **bad))
        for bad in (batches[:-1], batches[::-1], batches + batches[:1]):
            with self.assertRaises(ValueError):
                pairs(ref, bad)

    def test_reject_unverified_and_misaligned_inputs(self):
        rows, sample, kw = self.inputs()
        kw.update(source="global")
        with self.assertRaises(ValueError):
            linear_sample(self.linear, rows, sample, **kw)
        for changes in (dict(source="bad"), dict(expected_inputs="f"*64), dict(batch_size=0),
                        dict(artifact_sha256="bad"), dict(expected_sample_digest="e"*64)):
            with self.assertRaises(ValueError):
                linear_sample(self.model, rows, sample, **(kw | changes))
        altered = replace(sample, indices=sample.indices[::-1])
        with self.assertRaises(ValueError):
            linear_sample(self.model, rows, altered, **dict(kw, expected_sample_digest=altered.binding))
        rows.data.series[0].values[0] += 1
        with self.assertRaises(ValueError):
            linear_sample(self.model, rows, sample, **kw)
