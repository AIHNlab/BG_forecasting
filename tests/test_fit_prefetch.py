"""Real native CPU updates on synthetic windows, with and without prefetch."""
from dataclasses import replace
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers import native
from trainers.native_run import random_state, restore_random


def synthetic(role):
    record = Recording("Ohio2018", role, "visit", Path(), Clinical("synthetic"))
    i = np.arange(56)
    frame = pd.DataFrame(dict(timestamp=pd.date_range("2024-01-01", periods=len(i), freq="5min"),
                              cbg=95. + i, bolus=np.where(i % 7 == 0, 2., np.nan),
                              carbInput=np.where(i % 11 == 0, 15., np.nan)))
    return Series(record, role, frame, Settings(steps=48, mask_probability=.5))


class FitPrefetchTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_random, random_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = synthetic("train")
        stats = TrainingStats([train])
        self.train = Windows([train], stats, augment=True)
        self.val = Windows([synthetic("validation")], stats)
        self.plan = native.Plan(epochs=7, batch_size=4, learning_rate=.0001, token_size=16,
                                encoder_layers=1, weight_decay=.01, patience=None, seed=43,
                                lr_interval=1, batches_per_epoch=5)

    def fit(self, name, until, **options):
        path = self.root / name
        _, history = native.fit(self.train, self.val, self.plan, path, digest="synthetic",
                                expected={"Ohio"}, until_update=until, checkpoint_every=2,
                                device="cpu", **options)
        state = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
        self.assertEqual(state["history"], history)
        self.assertEqual((state["update"], state["draws"], state["status"]),
                         (until, until*self.plan.batch_size, "paused"))
        # Compare the live next draws as well as the checkpoint's saved RNGs.
        state["next_random"] = (torch.rand(8), random.random(), np.random.rand())
        # Wall times, throughput, RSS and save timings are intentionally variable.
        state.pop("performance")
        return state

    def same(self, a, b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.same(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.same(x, y)
        else:
            self.assertEqual(a, b)

    def test_exact_interrupted_and_uninterrupted(self):
        # Update 7 pauses mid-epoch after a validation. Update 9 crosses
        # the 33-origin shuffle boundary, and update 10 ends the next epoch.
        # Hide only this optional module. Preserve PyTorch's lazy imports.
        key = "trainers.prefetch"
        previous = sys.modules.get(key)
        sys.modules[key] = None
        try:
            direct = self.fit("serial", 11)
            paused = self.fit("pause_serial", 7)
        finally:
            if previous is None:
                del sys.modules[key]
            else:
                sys.modules[key] = previous
        self.assertEqual([r["update"] for r in direct["history"]], [5, 7, 10])
        self.assertTrue(direct["optimizer"]["state"])
        self.assertNotIn("prefetch_training", direct["config"]["plan"])
        self.same(direct, self.fit("ahead", 11, prefetch_training=True))
        self.same(paused, self.fit("pause_ahead", 7, prefetch_training=True))
        self.same(direct, self.fit("pause_serial", 11, resume=True, prefetch_training=True))
        self.same(direct, self.fit("pause_ahead", 11, resume=True, prefetch_training=False))

    def test_forward_failure_joins_producer_and_allows_resume(self):
        original = native.forward
        producers = []

        def fail(model, batch):
            if model.training:
                producers.extend(t for t in threading.enumerate() if t.name == "native-prefetch")
                raise RuntimeError("synthetic forward failure")
            return original(model, batch)

        self.fit("broken", 2, prefetch_training=True)
        with patch.object(native, "forward", fail), self.assertRaisesRegex(RuntimeError, "synthetic forward"):
            self.fit("broken", 4, resume=True, prefetch_training=True)
        self.assertEqual(len(producers), 1)
        self.assertFalse(producers[0].is_alive())
        self.same(self.fit("clean", 4), self.fit("broken", 4, resume=True, prefetch_training=True))

    def test_reject_non_boolean_before_creating_output(self):
        with self.assertRaisesRegex(ValueError, "prefetch_training"):
            self.fit("invalid", 1, prefetch_training=1)
        self.assertFalse((self.root / "invalid").exists())

    def test_validation_prefetch_parity_and_resume(self):
        both = dict(prefetch_training=True, prefetch_validation=True)
        serial = self.fit("serial", 11)
        self.assertEqual([r["update"] for r in serial["history"]], [5, 7, 10])
        self.assertIsNotNone(serial["scheduler"])
        self.assertNotIn("prefetch_validation", serial["config"])
        self.same(serial, self.fit("validation", 11, prefetch_validation=True))
        self.same(serial, self.fit("combined", 11, **both))
        # Pause before the mid-epoch cycle ends, resume with both producers.
        self.fit("pause", 6)
        self.same(serial, self.fit("pause", 11, resume=True, **both))
        self.same(self.fit("base", 7), self.fit("restart", 7, **both))
        self.same(serial, self.fit("restart", 11, resume=True))

    def test_validation_tail_and_exclusive_producers(self):
        original, forward = Windows.__getitem__, native.forward
        indices, sizes, workers = [], [], []

        def read(data, index):
            worker = threading.current_thread()
            self.assertEqual(worker.name, "native-prefetch")
            if not workers or workers[-1] is not worker:
                self.assertFalse(any(t.is_alive() for t in workers))
                workers.append(worker)
            if data is self.val:
                indices.append(index)
            return original(data, index)

        def capture(model, batch):
            self.assertIs(threading.current_thread(), threading.main_thread())
            if not model.training:
                sizes.append(len(batch["origin"]))
            return forward(model, batch)

        with patch.object(Windows, "__getitem__", read), patch.object(native, "forward", capture):
            self.fit("tails", 11, prefetch_training=True, prefetch_validation=True)
        self.assertEqual(indices, list(range(33))*3)
        self.assertEqual(sizes, ([4]*8 + [1])*3)
        self.assertFalse(any(t.is_alive() for t in workers))

    def test_validation_worker_failure_and_recovery(self):
        original = Windows.__getitem__
        producers = []

        def fail(data, index):
            if data is self.val and index == 6:
                producers.append(threading.current_thread())
                raise LookupError("validation read")
            return original(data, index)

        both = dict(prefetch_training=True, prefetch_validation=True)
        with patch.object(Windows, "__getitem__", fail), self.assertRaisesRegex(LookupError, "validation read"):
            self.fit("broken", 8, **both)
        self.assertEqual(len(producers), 1)
        self.assertFalse(producers[0].is_alive())
        self.same(self.fit("clean", 8), self.fit("broken", 8, resume=True, **both))

    def test_validation_reject_unsafe_mode(self):
        with self.assertRaisesRegex(ValueError, "prefetch_validation"):
            self.fit("invalid", 1, prefetch_validation=1)
        self.assertFalse((self.root / "invalid").exists())
        from trainers.prefetch import prefetch, validation_batches
        with self.assertRaises(ValueError), validation_batches(self.train, 4):
            self.fail()
        with validation_batches(self.val, 4):
            with self.assertRaises(ValueError), validation_batches(self.val, 4):
                self.fail()

            sampler = native.UniformWindowSampler(self.train, draws=8, seed=42)
            loader = native.DataLoader(self.train, batch_size=4, sampler=sampler, generator=torch.Generator())
            with self.assertRaises(RuntimeError), prefetch(loader):
                self.fail()

    def test_other_architectures_validate_with_identical_rng(self):
        for plan in (replace(self.plan, architecture="matched", mode="none"), native.lstm_plan(self.plan)):
            with self.subTest(architecture=plan.architecture):
                data = self.val
                if plan.architecture == "lstm":
                    data = native.lstm_windows(data)
                    data.cfg = data.series[0].cfg = replace(data.cfg, steps=72)
                model = native.build(data, plan)
                initial = random_state()
                reference = native.evaluate(model, data, 4, expected={"Ohio"})
                expected_state = random_state()
                restore_random(initial)
                actual = native.evaluate(model, data, 4, expected={"Ohio"}, prefetch_validation=True)
                self.same(expected_state, random_state())
                self.same(reference, actual)
