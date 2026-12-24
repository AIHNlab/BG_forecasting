"""Generated pack, synthetic paused checkpoints and private point forecasts."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, Windows
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.frozen_outer_points import predict_frozen_points
from trainers.native import build, lstm_plan, lstm_windows
from trainers.outer_chronos import full_prediction_digest
from trainers.native_pilot import PLAN
from trainers.native_run import Selection, input_digest
from trainers.outer_forecasts import _OuterRows
from trainers.verified_validation import read_verified_validation


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def generated(name, role):
    name = "Ohio2018" if name == "Ohio" else name
    r = Recording(name, role, "testing" if role == "test" else "v", Path(), Clinical(name))
    times = pd.date_range("2022", periods=50, freq=f"{r.cadence}min")
    return Series(r, role, pd.DataFrame(dict(timestamp=times, cbg=100.+np.arange(50))), Settings())



SMALL = replace(PLAN, encoder_layers=1, token_size=16)


def fixture(root, plan=SMALL, partition="test"):
    path = root / "snapshot"
    path.mkdir()
    blocks = {role: [generated(c, role) for c in sorted(DEVELOPMENT)]
              for role in ("train", "validation")}
    pack = root / "generated.npz"
    split = "d"*64
    write_pack(blocks, split, pack)
    data = datasets(read_pack(pack, split))
    train, val = data["train"], data["validation"]
    inputs = input_digest(train, val)
    scaler = sha256(json.dumps(train.stats.state(), sort_keys=True).encode()).hexdigest()
    shared = dict(plan=plan, split=split, inputs=inputs, train_windows=len(train),
                  validation_windows=len(val))
    verified = read_verified_validation(pack, archive_sha256=pin(pack),
                                            scaler_sha256=scaler, **shared)
    name = "Ohio" if partition == "test" else "Shanghai_T1DM"
    s = generated(name, partition)
    outer = Windows([s], val.stats)
    if plan.architecture == "lstm":
        outer, val = lstm_windows(outer), lstm_windows(val)
    rows = _OuterRows(outer, partition=partition, expected_cohorts={name},
                          settings=outer.cfg, expected_visits=[s.record.key])
    with torch.random.fork_rng(devices=[]):
        weights = build(val, plan).state_dict()
    selected = plan.batches_per_epoch
    step = selected + 3
    config = dict(shared, plan=asdict(plan), package_sha256="a"*64, objective=plan.objective,
                  settings=asdict(val.cfg), stats=val.stats.state())
    metrics = dict(windows=[2]*3, people=[1]*3, rmse=[1.]*3, mae=[1.]*3)
    report = dict(update=selected, cycle_end=False, cohorts={c: metrics for c in DEVELOPMENT},
                  rmse=[1.]*3, score=1., alarm_bce=[1., 1.] if plan.architecture == "native" and plan.optimize_alarms else None)
    selection = Selection()
    selection.observe(1., selected, cycle_end=False, patience=1, min_delta=.05)
    best = dict(config, update=selected, epoch=0, draws=selected*plan.batch_size,
                report=report, model=weights)
    latest = dict(config=config, status="paused", update=step, draws=step*plan.batch_size,
                  best=best, model=weights, performance=[dict(update=step)],
                  history=[report], selection=asdict(selection))
    if plan.architecture == "timexer":
        latest["version"] = dict(commit=None, dirty=None)
        best["version"] = dict(commit=None, dirty=None)
    torch.save(latest, path/"latest.pt")
    torch.save(best, path/"best.pt")
    kw = dict(shared, purpose="outer_frozen", partition=partition, outer_inputs=input_digest(outer),
              validation_digest=verified.validation_digest, latest_sha256=pin(path/"latest.pt"),
              best_sha256=pin(path/"best.pt"), package_sha256="a"*64,
              update=step, best_update=selected)
    return path, verified, rows, kw


class FrozenPointTests(unittest.TestCase):
    def test_all_arms_points_only(self):
        for plan in (SMALL, replace(SMALL, mode="none", optimize_alarms=False),
                     replace(SMALL, mode="cgm", ablation="no_metadata"),
                     replace(SMALL, architecture="matched", mode="none"), lstm_plan(SMALL)):
            with self.subTest(plan=plan), TemporaryDirectory() as tmp:
                path, verified, rows, kw = fixture(Path(tmp), plan)
                with patch.object(torch.Tensor, "sigmoid", side_effect=AssertionError):
                    result = predict_frozen_points(path, verified, rows, **kw)
                self.assertEqual(result.binding.plan, plan)
                self.assertEqual(result.binding.settings, rows.settings)
                self.assertEqual(result.predictions.shape, (len(rows), 24))
                self.assertFalse(result.predictions.flags.writeable)
                self.assertTrue(np.isfinite(result.predictions).all())
                self.assertFalse(hasattr(result, "heads") or hasattr(result, "policy"))
                self.assertNotIn("alarm_bce", result.report)
                self.assertEqual([r.count for r in result.participants], [21, 15, 3])
                self.assertEqual(result.binding.array_sha256, full_prediction_digest(
                    result.predictions, expected_inputs=kw["outer_inputs"]))
                result.reverify(result.prediction_sha256)

    def test_replay_and_binding(self):
        with TemporaryDirectory() as tmp:
            path, verified, rows, kw = fixture(Path(tmp), partition="holdout")
            result = predict_frozen_points(path, verified, rows, **kw)
            pin = result.prediction_sha256
            self.assertEqual(pin, predict_frozen_points(path, verified, rows, **kw).prediction_sha256)
            for change in (dict(partition="test"), dict(plan=replace(SMALL, seed=43)),
                           dict(best_update=1), dict(package_sha256="e"*64),
                           dict(best_sha256="e"*64), dict(latest_sha256="e"*64)):
                altered = replace(result, binding=replace(result.binding, **change))
                with self.assertRaises(ValueError):
                    altered.reverify(pin)
            altered = result.predictions.copy()
            altered[0, 0] += 1
            with self.assertRaises(ValueError):
                replace(result, predictions=altered).reverify(pin)

    def test_wrong_arm_pins_update_purpose_before_prediction(self):
        with TemporaryDirectory() as tmp, patch("trainers.frozen_outer_points._neural_pass") as run:
            path, verified, rows, kw = fixture(Path(tmp))
            for k in ("latest_sha256", "best_sha256", "package_sha256", "inputs", "split",
                      "outer_inputs", "validation_digest"):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    predict_frozen_points(path, verified, rows, **dict(kw, **{k: "e"*64}))
            for change in (dict(plan=replace(SMALL, mode="cgm")),
                           dict(plan=replace(SMALL, optimize_alarms=False)),
                           dict(plan=replace(SMALL, mode="none", architecture="matched")),
                           dict(update=kw["update"]+1), dict(best_update=1), dict(train_windows=1),
                           dict(purpose="validation_frozen"), dict(partition="holdout")):
                with self.assertRaises(ValueError):
                    predict_frozen_points(path, verified, rows, **(kw | change))
            for extra in (dict(model=object()), dict(predictions=np.empty((1, 24))), dict(binding=None)):
                with self.assertRaises(TypeError):
                    predict_frozen_points(path, verified, rows, **(kw | extra))
            series = rows.data.series[0]
            with patch.object(series, "origins", series.origins[::-1]), self.assertRaises(ValueError):
                predict_frozen_points(path, verified, rows, **kw)
            run.assert_not_called()

    def test_lstm_mask_is_independent_of_input_digest(self):
        with TemporaryDirectory() as tmp:
            path, verified, rows, kw = fixture(Path(tmp), lstm_plan(SMALL))
            raw = Windows([generated("Ohio", "test")], rows.data.stats)
            self.assertEqual(input_digest(raw), kw["outer_inputs"])
            self.assertEqual(rows.settings.mask_probability, 0.)
            wrong = _OuterRows(raw, partition="test", settings=Settings(),
                               expected_visits=rows.visits, expected_cohorts=rows.cohorts)
            with self.assertRaises(ValueError):
                predict_frozen_points(path, verified, wrong, **kw)
