"""Generated pack, synthetic paused checkpoints and a validation-bound policy."""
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
from trainers.alarm_policy import PolicyBinding, freeze_policy, load_policy
from trainers.frozen_checkpoint import load_frozen_checkpoint
from trainers.frozen_outer_neural import predict_frozen_outer
from trainers.frozen_outer_points import predict_frozen_points
from trainers.native import build, forward
from trainers.native_pilot import PLAN
from trainers.native_run import Selection, input_digest
from trainers.outer_alarms import alarm_prediction_digest
from trainers.outer_forecasts import _OuterRows
from trainers.validation_predictions import PRIMARY, predict_validation
from trainers.verified_validation import read_verified_validation


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def generated(name, role):
    diagnosis = "type1" if name in PRIMARY else "unknown_diagnosis_type"
    name = "Ohio2018" if name == "Ohio" else name
    r = Recording(name, role, "testing" if role == "test" else "v", Path(), Clinical(name, diagnosis))
    times = pd.date_range("2022", periods=50, freq=f"{r.cadence}min")
    return Series(r, role, pd.DataFrame(dict(timestamp=times, cbg=100.+np.arange(50))), Settings())


class FrozenOuterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.path = root / "snapshot"
        cls.path.mkdir()
        plan = replace(PLAN, encoder_layers=1, token_size=16)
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
        cls.verified = read_verified_validation(pack, archive_sha256=pin(pack),
                                                scaler_sha256=scaler, **shared)
        s = generated("Ohio", "test")
        outer = Windows([s], val.stats)
        cls.rows = _OuterRows(outer, partition="test", expected_cohorts={"Ohio"},
                              settings=Settings(), expected_visits=[s.record.key])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = build(val, plan).eval().requires_grad_(False)
        weights = model.state_dict()
        output = predict_validation(model, cls.verified.validation, expected=DEVELOPMENT,
                                    batch_size=plan.batch_size)
        selected = plan.batches_per_epoch
        step = selected + 3
        config = dict(shared, plan=asdict(plan), package_sha256="a"*64, objective=plan.objective,
                      settings=asdict(val.cfg), stats=val.stats.state())
        report = dict(update=selected, cycle_end=False, **output.report)
        selection = Selection()
        selection.observe(report["score"], selected, cycle_end=False,
                          patience=plan.patience, min_delta=plan.min_delta)
        best = dict(config, update=selected, epoch=0, draws=selected*plan.batch_size,
                    report=report, model=weights)
        latest = dict(config=config, status="paused", update=step, draws=step*plan.batch_size,
                      best=best, model=weights, performance=[dict(update=step)],
                      history=[report], selection=asdict(selection))
        torch.save(latest, cls.path/"latest.pt")
        torch.save(best, cls.path/"best.pt")
        binding = PolicyBinding("a"*64, pin(cls.path/"best.pt"), cls.verified.validation_digest,
                                split, selected, "low", .5)
        policy = root / "policy"
        policy_sha = freeze_policy(policy, output, binding=binding)
        cls.kw = dict(shared, purpose="outer_frozen", partition="test", policy_path=policy,
                      policy_sha256=policy_sha, binding=binding, outer_inputs=input_digest(outer),
                      validation_digest=cls.verified.validation_digest,
                      latest_sha256=pin(cls.path/"latest.pt"), best_sha256=binding.checkpoint_sha256,
                      package_sha256=binding.package_sha256, update=step, best_update=selected)

    def predict(self, **changes):
        return predict_frozen_outer(self.path, self.verified, self.rows, **(self.kw | changes))

    def test_bound_replay(self):
        result = self.predict()
        output = result.output
        b = result.binding
        digest = alarm_prediction_digest(
            self.rows, forecasts=output.predictions, **output.heads, package_sha256=b.package_sha256,
            checkpoint_sha256=b.checkpoint_sha256, selected_update=b.selected_update,
            split_digest=b.split_digest, validation_input_digest=self.verified.validation_digest)
        self.assertEqual(result.prediction_sha256, digest)
        self.assertEqual(self.predict().prediction_sha256, digest)
        self.assertFalse(output.predictions.flags.writeable)
        self.assertEqual(result.policy_sha256, self.kw["policy_sha256"])
        policy = load_policy(self.kw["policy_path"], expected_sha256=result.policy_sha256, binding=b)
        self.assertEqual(b.validation_input_digest, self.verified.validation_digest)
        self.assertTrue(policy.disabled)
        self.assertEqual(policy.reason, "no_events")

    def test_single_pass_points_match_separate_replay(self):
        for partition, cohort in (("test", "Ohio"), ("holdout", "Shanghai_T1DM")):
            with self.subTest(partition=partition):
                s = generated(cohort, partition)
                data = Windows([s], self.verified.validation.stats)
                rows = _OuterRows(data, partition=partition, expected_cohorts={cohort},
                                  settings=data.cfg, expected_visits=[s.record.key])
                kw = dict(self.kw, partition=partition, outer_inputs=input_digest(data), batch_size=13)
                with patch("trainers.outer_predict.forward", wraps=forward) as calls, \
                        patch("trainers.frozen_outer_points._neural_pass", side_effect=AssertionError):
                    result = predict_frozen_outer(self.path, self.verified, rows, **kw)
                    points = result.points
                    self.assertIs(points.predictions, result.output.predictions)
                    self.assertEqual(calls.call_count, (len(rows) + 12) // 13)
                self.assertFalse(points.predictions.flags.writeable)
                self.assertTrue(all(not a.flags.writeable for a in result.output.heads.values()))
                self.assertNotIn("alarm_bce", points.report)
                self.assertIn("alarm_bce", result.output.report)
                self.assertNotEqual(points.prediction_sha256, result.prediction_sha256)
                with self.assertRaises(ValueError):
                    points.reverify(result.prediction_sha256)

                # Independent point-only reference outside the one-pass guard.
                for key in ("binding", "policy_path", "policy_sha256"):
                    del kw[key]
                reference = predict_frozen_points(self.path, self.verified, rows, **kw)
                self.assertEqual(points.binding, reference.binding)
                self.assertEqual(points.report, reference.report)
                self.assertEqual(points.participants, reference.participants)
                np.testing.assert_array_equal(points.predictions, reference.predictions)
                points.reverify(reference.prediction_sha256)

                # Even a forced mutation through the alarm alias invalidates both pins.
                array = result.output.predictions
                array.flags.writeable = True
                array[-1, -1] += 1.
                array.flags.writeable = False
                with self.assertRaises(ValueError):
                    points.reverify(reference.prediction_sha256)
                b = result.binding
                changed = alarm_prediction_digest(
                    rows, forecasts=array, **result.output.heads, package_sha256=b.package_sha256,
                    checkpoint_sha256=b.checkpoint_sha256, selected_update=b.selected_update,
                    split_digest=b.split_digest, validation_input_digest=self.verified.validation_digest)
                self.assertNotEqual(changed, result.prediction_sha256)

    def test_wrong_pins_and_purpose(self):
        with patch("trainers.frozen_outer_neural._predict_outer") as inference:
            for field in ("policy_sha256", "package_sha256", "split", "inputs", "outer_inputs",
                          "validation_digest", "latest_sha256", "best_sha256"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.predict(**{field: "e"*64})
            for change in (dict(purpose="validation_frozen"), dict(partition="holdout"),
                           dict(update=4), dict(best_update=5), dict(train_windows=1),
                           dict(plan=replace(PLAN, optimize_alarms=False)),
                           dict(binding=replace(self.kw["binding"], direction="high"))):
                with self.assertRaises(ValueError):
                    self.predict(**change)
            inference.assert_not_called()
        with self.assertRaises(TypeError):
            self.predict(model=object())
        with self.assertRaises(TypeError):
            self.predict(forecasts=np.zeros((1, 24)))
        with self.assertRaises(ValueError):
            load_frozen_checkpoint(self.path, self.verified.validation, purpose="outer_frozen",
                                    **{k: self.kw[k] for k in ("plan", "package_sha256", "split",
                                       "inputs", "train_windows", "validation_windows", "update",
                                       "best_update")})

    def test_both_file_pins_precede_deserialization(self):
        for changed in ("latest.pt", "best.pt"):
            with self.subTest(changed=changed), TemporaryDirectory() as tmp:
                path = Path(tmp)
                for name in ("latest.pt", "best.pt"):
                    raw = (self.path/name).read_bytes()
                    (path/name).write_bytes(raw + (b"changed" if name == changed else b""))
                with patch("torch.load", side_effect=AssertionError), \
                        self.assertRaisesRegex(ValueError, "snapshot hashes"):
                    predict_frozen_outer(path, self.verified, self.rows, **self.kw)

    def test_same_shape_other_arm_cannot_use_policy(self):
        other = replace(self.kw["plan"], mode="cgm")
        with patch("trainers.frozen_outer_neural._predict_outer") as inference:
            with self.assertRaisesRegex(ValueError, "plan"):
                self.predict(plan=other)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)
                for name in ("latest.pt", "best.pt"):
                    state = torch.load(self.path/name, weights_only=True, map_location="cpu")
                    for config in ([state["config"], state["best"]] if name == "latest.pt" else [state]):
                        config["plan"] = asdict(other)
                    torch.save(state, path/name)
                with patch("torch.load", side_effect=AssertionError), self.assertRaises(ValueError):
                    predict_frozen_outer(path, self.verified, self.rows, **self.kw)
                pins = dict(plan=other, best_sha256=pin(path/"best.pt"),
                            latest_sha256=pin(path/"latest.pt"))
                with self.assertRaises(ValueError):
                    predict_frozen_outer(path, self.verified, self.rows, **(self.kw | pins))
                pins["binding"] = replace(self.kw["binding"], checkpoint_sha256=pins["best_sha256"])
                with self.assertRaises(ValueError):
                    predict_frozen_outer(path, self.verified, self.rows, **(self.kw | pins))
            inference.assert_not_called()

    def test_unclosed_segment_and_mutated_inputs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            latest = torch.load(self.path/"latest.pt", weights_only=True, map_location="cpu")
            latest["status"] = "checkpoint"
            torch.save(latest, path/"latest.pt")
            (path/"best.pt").write_bytes((self.path/"best.pt").read_bytes())
            with self.assertRaisesRegex(ValueError, "segment boundary"):
                predict_frozen_outer(path, self.verified, self.rows,
                                     **dict(self.kw, latest_sha256=pin(path/"latest.pt")))
        for data in (self.verified.validation, self.rows.data):
            series = data.series[0]
            with patch.object(series, "values", series.values+1.), self.assertRaises(ValueError):
                self.predict()
