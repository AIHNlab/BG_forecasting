"""Synthetic frozen point replay. All files live in temporary directories."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from architectures.timexer import TimeXer
from trainers.alarm_policy import PolicyBinding
from trainers.frozen_outer_neural import predict_frozen_outer
from trainers.frozen_outer_points import predict_frozen_points
from trainers.native import build, forward, timexer_plan
from trainers.native_metrics import Metrics
from trainers.outer_predict import _check_model, _predict_outer

if __package__:
    from .test_frozen_outer_points import SMALL, fixture, pin
else:
    from test_frozen_outer_points import SMALL, fixture, pin


PLAN = timexer_plan(SMALL)


class TimeXerOuterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(202)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path, self.verified, self.rows, self.kw = fixture(Path(tmp.name), PLAN)

    def replay(self, **changes):
        return predict_frozen_points(self.path, self.verified, self.rows, **(self.kw | changes))

    @torch.inference_mode()
    def test_order_scale_support_singleton_tail_and_replay(self):
        size = len(self.rows) - 1
        with patch.object(torch.Tensor, "sigmoid", side_effect=AssertionError), \
                patch("trainers.outer_predict.forward", wraps=forward) as calls:
            result = self.replay(batch_size=size)
        self.assertEqual([len(c.args[1]["x"]) for c in calls.call_args_list], [size, 1])
        self.assertFalse(hasattr(result, "heads"))
        self.assertNotIn("alarm_bce", result.report)
        self.assertEqual(result.predictions.shape, (len(self.rows), 24))
        self.assertFalse(result.predictions.flags.writeable)
        self.assertTrue(np.isfinite(result.predictions).all())
        self.assertEqual([p.count for p in result.participants], [21, 15, 3])
        model = build(self.rows.data, PLAN).eval().requires_grad_(False)
        state = torch.load(self.path / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        stats = self.rows.data.stats
        expected, metrics = [], Metrics()
        for batch in DataLoader(self.rows, batch_size=size, shuffle=False):
            y = model(batch["x"], batch["metadata"]) * stats.scale[0] + stats.mean[0]
            expected.append(y.numpy())
            metrics.add(batch, y)
        np.testing.assert_array_equal(result.predictions, np.concatenate(expected))
        report = metrics.report(self.rows.cohorts)
        self.assertIsNone(report.pop("alarm_bce"))
        self.assertEqual(result.report, report)
        replay = self.replay(batch_size=size)
        replay.reverify(result.prediction_sha256)
        self.assertEqual(result.participants, replay.participants)
        whole = self.replay(batch_size=len(self.rows))
        np.testing.assert_allclose(whole.predictions, result.predictions, atol=5e-5, rtol=1e-6)
        np.testing.assert_allclose(whole.report["rmse"], report["rmse"], atol=5e-5)
        self.assertNotEqual(whole.prediction_sha256, result.prediction_sha256)

    def test_holdout_and_output_binding(self):
        with TemporaryDirectory() as tmp:
            path, verified, rows, kw = fixture(Path(tmp), PLAN, partition="holdout")
            out = predict_frozen_points(path, verified, rows, **kw)
        out.reverify(out.prediction_sha256)
        for changes in (dict(partition="test"), dict(plan=replace(PLAN, seed=43)),
                        dict(package_sha256="f"*64), dict(outer_inputs="f"*64)):
            with self.assertRaises(ValueError):
                replace(out, binding=replace(out.binding, **changes)).reverify(out.prediction_sha256)
        with self.assertRaises(ValueError):
            replace(out, predictions=out.predictions[::-1]).reverify(out.prediction_sha256)
        with self.assertRaises(ValueError):
            out.reverify("f"*64)
        self.assertTrue(np.isfinite(out.predictions).all())

    def test_pins_and_purpose_before_prediction(self):
        with patch("trainers.frozen_outer_points._neural_pass") as run:
            for key in ("latest_sha256", "best_sha256", "package_sha256", "split", "inputs",
                        "validation_digest", "outer_inputs"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    self.replay(**{key: "f"*64})
            for change in (dict(plan=replace(PLAN, token_size=32)), dict(plan=SMALL),
                           dict(plan=replace(PLAN, architecture="matched")),
                           dict(partition="holdout"), dict(purpose="validation_frozen"),
                           dict(update=self.kw["update"]+1), dict(best_update=1)):
                with self.assertRaises(ValueError):
                    self.replay(**change)
            for series in (self.verified.validation.series[0], self.rows.data.series[0]):
                with patch.object(series, "origins", series.origins[::-1]), self.assertRaises(ValueError):
                    self.replay()
            run.assert_not_called()

    def test_alarm_route_and_invalid_plans(self):
        for changes in (dict(mode="full"), dict(mode="cgm"), dict(optimize_alarms=True),
                        dict(channel_tokens=False), dict(include_metadata=False),
                        dict(ablation="no_metadata")):
            with self.assertRaises(ValueError):
                replace(PLAN, **changes)
        kw = self.kw
        binding = PolicyBinding(kw["package_sha256"], kw["best_sha256"], kw["validation_digest"],
                                kw["split"], kw["best_update"], "low", .5)
        with patch("trainers.frozen_outer_neural.load_policy") as load, self.assertRaises(ValueError):
            predict_frozen_outer(self.path, self.verified, self.rows, **kw, binding=binding,
                                 policy_path=None, policy_sha256="f"*64)
        load.assert_not_called()

    def test_model_identity_and_parameters(self):
        data = self.rows.data

        class Impostor(TimeXer):
            pass

        model = build(data, PLAN).eval().requires_grad_(False)
        self.assertIs(_check_model(model, data, PLAN, "cpu"), False)
        raw = _predict_outer(model, self.rows, plan=PLAN, settings=data.cfg,
                             stats=data.stats.state(), retain=True)
        self.assertIsNone(raw.heads)
        for other in (Impostor(steps=data.cfg.steps, support=data.stats.support,
                               width=16, layers=1), build(data, replace(PLAN, architecture="matched"))):
            with self.assertRaises(ValueError):
                _check_model(other.eval().requires_grad_(False), data, PLAN, "cpu")
        for change in (dict(token_size=32), dict(encoder_layers=2), dict(encoder_layers=True),
                       dict(architecture="matched")):
            with self.assertRaises(ValueError):
                _check_model(model, data, replace(PLAN, **change), "cpu")
        for key, value in (("patch", 12), ("clinical_support", frozenset({"invalid"})),
                           ("channel_tokens", None), ("include_metadata", False)):
            with patch.object(model.encoder_model, key, value), self.assertRaises(ValueError):
                _check_model(model, data, PLAN, "cpu")
        model.encoder_model.global_token.fill_(float("nan"))
        with self.assertRaises(ValueError):
            _check_model(model, data, PLAN, "cpu")

    def repin_versions(self, latest_version, embedded_version, saved_version):
        path, best_path = self.path / "latest.pt", self.path / "best.pt"
        latest = torch.load(path, map_location="cpu", weights_only=True)
        saved = torch.load(best_path, map_location="cpu", weights_only=True)
        for state, version in ((latest, latest_version), (latest["best"], embedded_version),
                               (saved, saved_version)):
            if version is None:
                state.pop("version", None)
            else:
                state["version"] = version
        torch.save(latest, path)
        torch.save(saved, best_path)
        return dict(latest_sha256=pin(path), best_sha256=pin(best_path))

    def test_staged_and_git_training_versions_independent_of_evaluator(self):
        with patch("trainers.native._version", side_effect=AssertionError):
            staged = self.replay()
            for dirty in (False, True):
                version = dict(commit="a1"*20, dirty=dirty)
                git = self.replay(**self.repin_versions(version, version, version))
                np.testing.assert_array_equal(git.predictions, staged.predictions)
                self.assertNotEqual(git.prediction_sha256, staged.prediction_sha256)

    def test_repinned_versions_rejected_before_prediction(self):
        staged = dict(commit=None, dirty=None)
        git = dict(commit="a"*40, dirty=False)
        invalid = (None, [], {}, dict(commit=git["commit"]), dict(git, extra=1),
                   dict(git, dirty=None), dict(git, commit=None), dict(git, dirty=0),
                   dict(git, dirty=1), dict(git, commit=123), dict(git, commit="a"*39),
                   dict(git, commit="a"*41), dict(git, commit="A"*40),
                   dict(git, commit="z"*40), dict(git, commit="a"*40+"\n"))
        cases = [(bad, bad, bad) for bad in invalid]
        # Valid records must agree across all three locations. Exercise each
        # location independently, including False == 0 in dict comparisons.
        for i in range(3):
            for other in (None, staged, dict(git, dirty=0), dict(git, dirty=True),
                          dict(git, commit="b"*40)):
                versions = [git]*3
                versions[i] = other
                cases.append(tuple(versions))
        cases.append((git, staged, staged))
        with patch("trainers.frozen_outer_points._neural_pass") as run:
            for versions in cases:
                with self.subTest(versions=versions):
                    pins = self.repin_versions(*versions)
                    with self.assertRaisesRegex(ValueError, "TimeXer version"):
                        self.replay(**pins)
            run.assert_not_called()

    def test_repinned_snapshot_type_confusion_and_selected_weights(self):
        path = self.path / "best.pt"
        original = path.read_bytes()
        for field, value in (("channel_tokens", 1), ("encoder_layers", True),
                             ("token_size", 16.), ("patch", 24.), ("weights", None)):
            path.write_bytes(original)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if field == "weights":
                saved["model"]["encoder_model.global_token"].add_(1.)
            else:
                saved["settings" if field == "patch" else "plan"][field] = value
            torch.save(saved, path)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.replay(best_sha256=pin(path))
