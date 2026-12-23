"""Synthetic CPU-only parity and lifecycle tests for native control prefetch."""
from contextlib import nullcontext
from pathlib import Path
import random
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, UniformWindowSampler, Windows
from trainers.native_run import random_state, restore_random
from trainers.prefetch import prefetch


def native_loader(draws=33, size=4, steps=48):
    clinical = Clinical("Ohio2018", "type1")
    record = Recording("Ohio2018", "fixture", "visit", Path(), clinical)
    i = np.arange(37)
    frame = pd.DataFrame(dict(timestamp=pd.date_range("2024-01-01", periods=37, freq="5min"),
                              cbg=100. + i, bolus=np.where(i % 5 == 0, 2., np.nan),
                              carbInput=np.where(i % 8 == 0, 10., np.nan)))
    series = Series(record, "train", frame, Settings(steps=steps, mask_probability=.5))
    train = Windows([series], TrainingStats([series]), augment=True)
    sampler = UniformWindowSampler(train, draws=draws, seed=43)
    return DataLoader(train, batch_size=size, sampler=sampler,
                      generator=torch.Generator().manual_seed(43))


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.initial = random_state()
        self.addCleanup(restore_random, self.initial)

    def assertSame(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertSame(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assertSame(a, b)
        else:
            self.assertEqual(left, right)

    def test_complete_batches_tail_iterator_and_rng(self):
        serial = native_loader()
        expected = list(serial)
        self.assertSame(random_state(), self.initial)
        self.assertEqual([len(b["origin"]) for b in expected], [4]*8 + [1])
        self.assertTrue(any(b["masked"].any() for b in expected))
        for depth in (1, 3):
            loader = native_loader()
            original = DataLoader.__iter__
            threads = []
            def record_thread(obj):
                threads.append(threading.current_thread())
                return original(obj)
            with patch.object(DataLoader, "__iter__", record_thread):
                with prefetch(loader, depth=depth) as iterator:
                    received = list(iterator)
                    self.assertEqual(list(iterator), [])
            self.assertEqual(threads, [threading.main_thread()])
            self.assertSame(expected, received)
            self.assertSame(loader.generator.get_state(), serial.generator.get_state())
            self.assertSame(random_state(), self.initial)

    def test_resume_after_speculation_beyond_shuffle_boundary(self):
        # Pool size is 14. Three batches consume 12 rows, a fourth changes
        # the cached permutation without committing a single extra update.
        loader = native_loader()
        reference = native_loader()
        expected = list(reference)
        crossed = threading.Event()
        original = Windows.__getitem__
        def watch(dataset, index):
            item = original(dataset, index)
            if index[1] == 1:
                crossed.set()
            return item
        with patch.object(Windows, "__getitem__", watch):
            with prefetch(loader) as it:
                first = [next(it) for _ in range(3)]
                self.assertTrue(crossed.wait(5))
                saved = random_state()
        self.assertSame(first, expected[:3])
        self.assertSame(saved, self.initial)
        self.assertEqual(loader.sampler._pass, 1)
        for resumed in (loader, native_loader()):
            resumed.sampler.set_epoch(0, skip=12)
            with prefetch(resumed, depth=2) as it:
                self.assertSame(list(it), expected[3:])
            resumed.sampler.set_epoch(1)
            reference.sampler.set_epoch(1)
            with prefetch(resumed) as it:
                self.assertSame(list(it), list(reference))
            self.assertSame(random_state(), saved)

    def test_consumer_rng_and_interrupt_replay(self):
        def run(threaded):
            loader = native_loader()
            result = []
            for skip in (0, 8):
                loader.sampler.set_epoch(2, skip=skip)
                scope = prefetch(loader, depth=3) if threaded else nullcontext(iter(loader))
                with scope as iterator:
                    for batch in iterator:
                        result.append((batch, torch.rand(3), random.random(), float(np.random.rand())))
                        if skip == 0 and len(result) == 2:
                            break
                if skip == 0:
                    checkpoint = random_state()
                    torch.rand(8)
                    np.random.rand()
                    random.random()
                    restore_random(checkpoint)
            return result, random_state(), loader.generator.get_state()
        baseline = run(False)
        restore_random(self.initial)
        self.assertSame(run(True), baseline)

    def test_strict_bound_and_cleanup_on_consumer_failure(self):
        loader = native_loader()
        calls = []
        filled = threading.Event()
        original = Windows.__getitem__
        def count(dataset, index):
            calls.append(threading.current_thread())
            if len(calls) == 8:
                filled.set()
            return original(dataset, index)
        with patch.object(Windows, "__getitem__", count):
            with self.assertRaises(KeyboardInterrupt):
                with prefetch(loader, depth=2) as it:
                    self.assertTrue(filled.wait(5))
                    raise KeyboardInterrupt
        self.assertEqual(len(calls), 8)
        self.assertTrue(all(t is calls[0] for t in calls))
        self.assertFalse(calls[0].is_alive())
        self.assertEqual(list(it), [])
        with prefetch(loader) as it:
            next(it)

    def test_producer_failure_follows_valid_batches(self):
        loader = native_loader()
        original = Windows.__getitem__
        calls = []
        def fail(dataset, index):
            calls.append(threading.current_thread())
            if len(calls) == 9:
                raise LookupError("synthetic failure")
            return original(dataset, index)
        with patch.object(Windows, "__getitem__", fail):
            with prefetch(loader, depth=3) as it:
                next(it)
                next(it)
                with self.assertRaisesRegex(LookupError, "synthetic failure"):
                    next(it)
        self.assertFalse(calls[0].is_alive())

    def test_reject_unsafe_configurations_and_reentry(self):
        loader = native_loader()
        for depth in (0, -1, True, 1.5):
            with self.assertRaises(ValueError), prefetch(loader, depth=depth):
                self.fail()
        for changes in ({"generator": None}, {"generator": torch.random.default_generator},
                        {"pin_memory": True}, {"num_workers": 1}, {"collate_fn": list}):
            opts = dict(batch_size=4, sampler=loader.sampler, generator=torch.Generator())
            unsafe = DataLoader(loader.dataset, **{**opts, **changes})
            with self.assertRaises(ValueError), prefetch(unsafe):
                self.fail()
        with prefetch(loader):
            with self.assertRaises(RuntimeError), prefetch(loader):
                self.fail()
        self.assertSame(random_state(), self.initial)
