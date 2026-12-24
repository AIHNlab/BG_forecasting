"""Synthetic CPU only. No checkpoint, Chronos installation or downloads."""
from dataclasses import replace
import random
import unittest

import numpy as np
import torch

from data.windows import Windows
from trainers.chronos_locked import outer_batches, validation_batches, validation_sample_pin
from trainers.chronos_reference import validation_sample
from trainers.chronos_timing import _seeded
from trainers.native_run import input_digest, random_state, restore_random
from trainers.origin_stats import participant_stats
from trainers.outer_chronos import (full_prediction_digest, outer_sample, paired_batches,
                                    prediction_batches)

if __package__:
    from .test_outer_chronos import adapter, series
else:
    from test_outer_chronos import adapter, series


class Toy:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        self.calls = []
        self.fail = False

    def predict(self, context, **kw):
        self.calls.append(tuple(context.shape))
        noise = torch.rand(len(context), kw["num_samples"], kw["prediction_length"])
        values = context[:, -1, None, None] + noise + random.random() + np.random.random()
        if self.fail:
            raise RuntimeError("after draws")
        return values


def interfere():
    random.random()
    np.random.random(7)
    torch.rand(13)


class LockedTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_random, random_state())
        self.toy = Toy()
        self.rows = adapter(series(person="z", n=55), series(person="a", n=58))
        self.inputs = input_digest(self.rows.data)
        self.sample = outer_sample(self.rows, expected_inputs=self.inputs)
        self.kw = dict(expected_inputs=self.inputs, expected_sample=self.sample.binding,
                       purpose="outer_frozen", partition="test", history=512, device="cpu")
        parts = [series(person=p, n=n, role="validation") for p, n in (("z",55), ("a",58))]
        self.view = validation_sample(Windows(parts, self.rows.data.stats), split="a"*64,
                                      expected_split="a"*64, expected={"Ohio"})
        self.vkw = dict(expected_sample=validation_sample_pin(self.view, expected_split="a"*64),
                        expected_split="a"*64, purpose="validation_frozen", history=512, device="cpu")

    def outer(self, **changes):
        return outer_batches(self.toy, self.rows, self.sample, **(self.kw | changes))

    def validation(self, **changes):
        return validation_batches(self.toy, self.view, **(self.vkw | changes))

    def isolated_next(self, stream):
        before = random_state()
        try:
            return next(stream)
        finally:
            after = random_state()
            self.assertTrue(torch.equal(before.pop("torch"), after.pop("torch")))
            self.assertEqual(before, after)

    def consume(self, stream):
        items = []
        while True:
            try:
                items.append(self.isolated_next(stream))
            except StopIteration:
                return items
            interfere()

    def test_uninterrupted_seed_and_pairing(self):
        for history in (512, 6):
            reference = Toy()
            with _seeded(None):
                direct = list(prediction_batches(reference, self.rows, self.sample,
                              expected_inputs=self.inputs, history=history, batch_size=16))
            self.toy.calls.clear()
            batches = self.consume(self.outer(history=history))
            self.assertEqual(self.toy.calls, [(16, history), (3, history)])
            validation = self.consume(self.validation(history=history))
            self.assertEqual(self.toy.calls, [(16, history), (3, history)]*2)
            self.assertEqual(len(participant_stats(self.view, validation)), 6)
            full = np.zeros((len(self.rows),24), np.float32)
            full.flags.writeable = False
            paired = list(paired_batches(self.sample, batches, full, history=history,
                          expected_prediction_digest=full_prediction_digest(full, expected_inputs=self.inputs)))
            self.assertEqual(len(paired), 2)
            for (ids, pred, _), (_, val), ref in zip(paired, validation, direct):
                self.assertEqual(ids, ref.indices)
                self.assertTrue(torch.equal(pred, ref.predictions))
                self.assertTrue(torch.equal(val, pred))

    def test_failure_after_randomness_and_close(self):
        for stream in (self.outer(), self.validation()):
            self.toy.fail = False
            self.isolated_next(stream)
            interfere()
            self.toy.fail = True
            with self.assertRaisesRegex(RuntimeError, "after draws"):
                self.isolated_next(stream)
        self.toy.fail = False
        stream = self.outer()
        self.isolated_next(stream)
        stream.close()
        with self.assertRaises(StopIteration):
            self.isolated_next(stream)

    def test_scope_pin_and_model(self):
        for stream in (self.validation(expected_sample="b"*64), self.validation(expected_split="b"*64),
                       self.validation(purpose="outer_frozen"), self.outer(purpose="validation_frozen"),
                       self.outer(partition="holdout"), self.outer(expected_inputs="d"*64),
                       self.outer(expected_sample="b"*64), self.outer(history=12),
                       self.outer(device="cuda:0"), self.validation(device="cpu:0")):
            with self.assertRaises(ValueError):
                next(stream)
        for change in (lambda m:m.train(), lambda m:m.requires_grad_(True), lambda m:m.double(),
                       lambda m:m.register_buffer("bad",torch.zeros(1, dtype=torch.float64))):
            self.toy = Toy()
            change(self.toy.model)
            with self.assertRaises(ValueError):
                next(self.validation())
            self.assertFalse(self.toy.calls)

    def test_holdout_singleton_tail(self):
        rows = adapter(series("Shanghai_T1DM", n=32, role="holdout"))
        pin = input_digest(rows.data)
        sample = outer_sample(rows, expected_inputs=pin)
        stream = outer_batches(self.toy, rows, sample, purpose="outer_frozen", partition="holdout",
                               expected_inputs=pin, expected_sample=sample.binding,
                               history=512, device="cpu")
        self.assertEqual([len(b.indices) for b in self.consume(stream)], [16, 1])

    def test_sample_reordering(self):
        original = self.sample
        for indices in (list(original.indices), original.indices[::-1]):
            self.sample = replace(original, indices=indices)
            with self.assertRaises(ValueError):
                next(self.outer(expected_sample=self.sample.binding))
        self.sample = original
        for stream, data in ((self.outer(), self.rows.data), (self.validation(), self.view)):
            self.isolated_next(stream)
            data.series.reverse()
            with self.assertRaises(ValueError):
                self.isolated_next(stream)
