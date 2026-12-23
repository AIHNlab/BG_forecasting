"""Only generated CPU training inputs. No validation or model score output."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import unittest
from unittest.mock import patch

import torch

from data.windows import Settings
from trainers import prefetch_timing as pilot
from trainers.native_run import random_state


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.args = dict(plan=replace(pilot.PLAN, batch_size=4, encoder_layers=1,
                                      token_size=16, mode="none", optimize_alarms=False, seed=43),
                         settings=Settings(steps=48), updates=3)
        self.initial = random_state()
        self.addCleanup(pilot.restore_random, self.initial)

    def test_cpu_order_no_validation_or_artifacts(self):
        output = StringIO()
        runs = []
        original = pilot.fit

        def observe(*args, **kwargs):
            runs.append((kwargs["prefetch_training"], kwargs["until_update"], args[3]))
            self.assertEqual(kwargs["device"], "cpu")
            self.assertEqual(kwargs["until_update"], kwargs["checkpoint_every"])
            print("not a report")
            return original(*args, **kwargs)

        with redirect_stdout(output), redirect_stderr(output), patch.object(pilot, "fit", observe), \
                patch("trainers.native.evaluate", side_effect=AssertionError):
            result = pilot.benchmark_prefetch(**self.args)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual([(v, u) for v, u, _ in runs],
                         [(False, 2), (True, 2), (False, 3), (True, 3), (True, 3), (False, 3)])
        self.assertTrue(all(not d.parent.exists() for _, _, d in runs))
        self.assertEqual(set(result), {"trials", "medians", "wall_speedup", "batch_size",
                                       "updates_per_trial"})
        for label in ("serial", "prefetch"):
            self.assertEqual(len(result["trials"][label]), 2)
            for times in result["trials"][label]:
                self.assertEqual(set(times), {"fit_wall_s", "block_s", "loader_wait_s"})
                self.assertGreaterEqual(times["fit_wall_s"], times["block_s"])
        self.assertGreater(result["wall_speedup"], 0.)
        json.dumps(result, allow_nan=False)
        pilot._same(self.initial, random_state())

    def test_mismatch_aborts_and_restores_rng(self):
        original = pilot.read_state
        paths = []

        def altered(path):
            state = original(path)
            paths.append(path)
            if len(paths) == 2:
                state["rng"]["torch"][0] ^= 1
            return state

        with patch.object(pilot, "read_state", altered), self.assertRaises(RuntimeError):
            pilot.benchmark_prefetch(**self.args)
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(not d.parent.exists() for d in paths))
        pilot._same(self.initial, random_state())

    def test_bounds_before_synthetic_generation(self):
        with patch.object(pilot, "synthetic", side_effect=AssertionError):
            for changes in (dict(updates=True), dict(updates=101), dict(updates=0),
                            dict(plan=replace(self.args["plan"], batches_per_epoch=3)),
                            dict(device="invalid"), dict(settings=Settings(stride=2))):
                with self.assertRaises(ValueError):
                    pilot.benchmark_prefetch(**{**self.args, **changes})
