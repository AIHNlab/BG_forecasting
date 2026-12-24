"""Generated participants and a CPU-only pipeline stub."""
from dataclasses import FrozenInstanceError, replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from trainers.chronos_locked import outer_batches
from trainers.chronos_receipt import freeze_chronos, MODEL_REVISION, WEIGHTS_SHA256
from trainers.native_run import input_digest
from trainers.outer_chronos import outer_sample

if __package__:
    from .test_chronos_locked import Toy
    from .test_outer_chronos import adapter, series
else:
    from test_chronos_locked import Toy
    from test_outer_chronos import adapter, series


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.toy = Toy()
        self.configure(adapter(series(person="z", n=55), series(person="a", n=58)))

    def configure(self, rows):
        self.rows = rows
        inputs = input_digest(rows.data)
        self.sample = outer_sample(rows, expected_inputs=inputs)
        self.lock = dict(purpose="outer_frozen", partition=rows.partition,
                         expected_inputs=inputs, expected_sample=self.sample.binding,
                         history=512, device="cpu")
        self.pins = dict(model_revision=MODEL_REVISION, weights_sha256=WEIGHTS_SHA256,
                         source_sha256="a"*64, environment_sha256="b"*64)

    def freeze(self, **changes):
        return freeze_chronos(self.toy, self.rows, self.sample,
                              **(self.lock | self.pins | changes))

    def test_locked_order_and_replay(self):
        self.assertNotEqual(sorted(self.sample.indices), list(self.sample.indices))
        for history in (512, 6):
            direct = list(outer_batches(Toy(), self.rows, self.sample,
                                        **(self.lock | dict(history=history))))
            receipt = self.freeze(history=history)
            receipt.reverify(self.sample, expected_sha256=receipt.prediction_sha256)
            self.assertEqual(receipt.predictions.dtype, np.float32)
            np.testing.assert_array_equal(receipt.predictions,
                                          torch.cat([b.predictions for b in direct]).numpy())
            self.assertEqual(receipt.prediction_sha256, self.freeze(history=history).prediction_sha256)
            with self.assertRaises(ValueError):
                receipt.predictions.setflags(write=True)
            with self.assertRaises(FrozenInstanceError):
                receipt.device = "cuda:0"

    def test_holdout_singleton_tail(self):
        self.configure(adapter(series("Shanghai_T1DM", n=32, role="holdout")))
        receipt = self.freeze()
        self.assertEqual(self.toy.calls, [(16, 512), (1, 512)])
        self.assertEqual(receipt.predictions.shape, (17, 24))
        self.assertEqual(receipt.partition, "holdout")

    def test_bad_pins_before_stream(self):
        with patch("trainers.chronos_receipt.outer_batches") as factory:
            for key, bad in dict(model_revision="0"*40, weights_sha256="f"*64,
                                 expected_sample="0"*64, expected_inputs="f"*64,
                                 environment_sha256="F"*64, source_sha256="a"*63,
                                 purpose="validation_frozen", partition="holdout",
                                 history=6.0, device="cuda").items():
                with self.subTest(field=key), self.assertRaises(ValueError):
                    self.freeze(**{key: bad})
            factory.assert_not_called()
        self.sample = replace(self.sample, indices=self.sample.indices[::-1])
        with self.assertRaises(ValueError):
            self.freeze(expected_sample=self.sample.binding)
        self.assertFalse(self.toy.calls)

    def test_receipt_tampering(self):
        r = self.freeze()
        pin = r.prediction_sha256
        with self.assertRaises(ValueError):
            r.reverify(self.sample, expected_sha256="e"*64)
        for field, value in dict(history=6, partition="holdout", device="cuda:0",
                                 model_revision="a"*40, weights_sha256="c"*64,
                                 environment_sha256="d"*64, source_sha256="d"*64,
                                 binding="f"*64, prediction_sha256="e"*64).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(r, **{field: value}).reverify(self.sample, expected_sha256=pin)
        for indices in (self.sample.indices[::-1], self.sample.indices[:-1],
                        (0,)*len(self.sample.indices)):
            with self.assertRaises(ValueError):
                r.reverify(replace(self.sample, indices=indices), expected_sha256=pin)
        a = r.predictions
        for invalid in (a[:-1], a.astype("f8"), a[::-1].copy(), np.full_like(a, np.nan)):
            invalid.flags.writeable = False
            with self.assertRaises(ValueError):
                replace(r, predictions=invalid).reverify(self.sample, expected_sha256=pin)
        with self.assertRaises(ValueError):
            replace(r, predictions=a.copy()).reverify(self.sample, expected_sha256=pin)

    def test_stream_integrity(self):
        first, tail = outer_batches(Toy(), self.rows, self.sample, **self.lock)
        def cut(i, j):
            return replace(first, indices=first.indices[i:j], predictions=first.predictions[i:j])
        for batches in ([], [first], [first, tail, tail], [tail, first],
                        [cut(0, 8), cut(8, 16), tail],
                        [first, replace(tail, binding="e"*64)],
                        [first, replace(tail, history=6)],
                        [first, replace(tail, predictions=tail.predictions.double())],
                        [first, replace(tail, predictions=torch.full_like(tail.predictions, torch.inf))]):
            with patch("trainers.chronos_receipt.outer_batches", return_value=iter(batches)):
                with self.assertRaises(ValueError):
                    self.freeze()

        def late_failure():
            yield first
            yield tail
            raise ValueError("post-yield guard")
        with patch("trainers.chronos_receipt.outer_batches", return_value=late_failure()):
            with self.assertRaisesRegex(ValueError, "post-yield guard"):
                self.freeze()
