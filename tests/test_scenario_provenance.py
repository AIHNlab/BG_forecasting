"""Synthetic regression checks for native replay and frozen linear evaluation."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.linear_batches import glucose_batches
from trainers.native import fit
from trainers.native_linear import Linear, _batches
from trainers.native_pilot import PLAN, synthetic
from trainers.native_run import input_digest
from trainers.validation_perturbations import SCENARIOS, validation_view


def pair(minutes):
    name = "Ohio2018" if minutes == 5 else "AI4Food"
    t = pd.date_range("2021-01-01", periods=100, freq=f"{minutes}min")
    frame = pd.DataFrame(dict(timestamp=t, cbg=110. + np.arange(len(t)) % 19))

    def make(role):
        record = Recording(name, role, "visit", None, Clinical(name))
        return Series(record, role, frame, Settings(steps=48))

    train = make("train")
    stats = TrainingStats([train])
    return Windows([train], stats), Windows([make("validation")], stats)


class ScenarioTests(unittest.TestCase):
    def test_legacy_and_view_digests(self):
        train, val = synthetic(count=16)
        # The unperturbed fixture must keep its digest when scenario tags are added.
        self.assertEqual(input_digest(train, val),
                         "b84549469d12cb4bf543418cdf49e75d1f0c8341048b8a2ac0b6c1a0ea117778")
        _, base = pair(5)  # No events, so removal and thinning are numeric no-ops.
        seen = {input_digest(base)}
        for scenario in SCENARIOS:
            for seed in (42, 43):
                view = validation_view(base, scenario, seed=seed)
                digest = input_digest(view)
                self.assertNotIn(digest, seen)
                seen.add(digest)
                self.assertEqual(digest, input_digest(validation_view(base, scenario, seed=seed)))
                with self.assertRaises(ValueError):
                    next(glucose_batches(view, 8))
                self.assertIsInstance(_batches(view, 8), DataLoader)

    def test_fit_and_resume_blocked_before_model_or_checkpoint(self):
        train, val = synthetic(count=16)
        view = validation_view(val, "cgm_outage_30")
        with TemporaryDirectory() as tmp, patch("trainers.native.build") as build:
            path = Path(tmp) / "arm"
            for resume in (False, True):
                with self.assertRaisesRegex(ValueError, "cannot be used for fitting"):
                    fit(train, view, PLAN, path, digest="generated", expected={"Ohio"},
                        until_update=1, resume=resume)
            build.assert_not_called()
            self.assertFalse(path.exists())

    def test_outage_matches_direct_indexing_and_retains_labels(self):
        for minutes in (5, 15):
            train, val = pair(minutes)
            model = Linear(train, batch_size=13)
            ordinary = model.evaluate(val, batch_size=13)
            for duration in (30, 60):
                view = validation_view(val, f"cgm_outage_{duration}")
                index = 0
                for batch in _batches(view, 13):
                    for j, row in enumerate(batch["x"]):
                        np.testing.assert_equal(row.numpy(), view[index]["x"])
                        for field in ("future", "offsets"):
                            np.testing.assert_equal(batch[field][j].numpy(), val[index][field])
                        index += 1
                self.assertEqual(index, len(val))
                report = model.evaluate(view, batch_size=13)
                self.assertGreater(report["filled_lags"], ordinary["filled_lags"])
                self.assertEqual(report["persistence"], ordinary["persistence"])
                with patch("trainers.native_linear._batches",
                           side_effect=lambda d, n: DataLoader(d, batch_size=n)):
                    self.assertEqual(model.evaluate(view, batch_size=13), report)

    def test_rewrap_relabel_and_holdout_rejected(self):
        train, val = pair(15)
        model = Linear(train)
        view = validation_view(val, "cgm_outage_60")
        rewrapped = Windows(view.series, val.stats)
        for action in (input_digest, model.evaluate, lambda d: next(glucose_batches(d, 8)),
                       lambda d: validation_view(d, "no_events")):
            with self.assertRaises(ValueError):
                action(rewrapped)
        view.partition = "train"
        with self.assertRaises(ValueError):
            Linear(view)
        view.partition = "validation"
        s = view.series[0]
        s.record = replace(s.record, dataset="Shanghai_T1DM")
        for action in (input_digest, model.evaluate):
            with self.assertRaises(ValueError):
                action(view)
        train.series[0].record = s.record
        with self.assertRaises(ValueError):
            Linear(train)
