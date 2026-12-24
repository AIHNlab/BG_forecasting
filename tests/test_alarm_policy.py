"""Synthetic private policy round trips and independent evidence tampering."""
from dataclasses import replace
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
from data.windows import Series, Settings, TrainingStats, Windows
from pipeline.native_data import DEVELOPMENT
from trainers.alarm_policy import PolicyBinding, freeze_policy, load_policy
from trainers.development_timing import timing_validation
from trainers.native_events import MINUTE
from trainers.validation_predictions import PRIMARY, ValidationOutput, calibrate, predict_validation
from trainers.verified_validation import _validation_digest


def validation(case="on", direction="low"):
    rows = []
    for name in sorted(DEVELOPMENT):
        source = "Ohio2018" if name == "Ohio" else name
        diagnosis = "type1" if name in PRIMARY else "unknown_diagnosis_type"
        if name.startswith("Tidepool"):
            diagnosis = "type2"
        record = Recording(source, "private-person", "private-visit", Path(),
                           Clinical(source, diagnosis, True))
        y = np.full(83, 110.)
        if case != "no_events":
            y[39:42] = 60. if direction == "low" else 190.
        if case == "no_exposure":
            y[:] = y[39]  # Already beyond the threshold at every origin.
        times = pd.date_range("1970-01-01", periods=len(y), freq=f"{record.cadence}min")
        rows.append(Series(record, "validation", pd.DataFrame(dict(timestamp=times, cbg=y)), Settings()))
    stats = TrainingStats.from_state(dict(mean=[110., 1., 1.], scale=[10., 1., 1.],
                                          count=[100, 0, 0], tokens=["type1"]))
    return Windows(rows, stats)


def synthetic(case="on", direction="low"):
    # Use the real loader, eligibility, visit assembly and independent input pin.
    data = validation(case, direction)
    pin = _validation_digest(data)
    model = torch.nn.Module().eval()
    model.register_parameter("anchor", torch.nn.Parameter(torch.zeros(1), requires_grad=False))
    model.optimize_alarms = True

    def forward(model, batch):
        t = batch["origin"]
        scores = torch.full((len(t), 1), -1000.)
        if case == "on":
            scores[t == 33 * 5 * MINUTE] = 1.55  # .82 on the fixed grid.
            scores[t == 58 * 5 * MINUTE] = -.4
        elif case == "no_feasible_cutoff":
            scores[t == 58 * 5 * MINUTE] = 1000.
        return None, torch.zeros(len(t), 24), scores, scores

    with patch("trainers.validation_predictions.forward", side_effect=forward):
        return predict_validation(model, data, expected=DEVELOPMENT), pin


class AlarmPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output, cls.pin = synthetic()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "alarm.json"
        self.binding = PolicyBinding("a"*64, "b"*64, self.pin, "d"*64, 100, "low", .5)

    def test_round_trip_and_no_overwrite(self):
        output = self.output
        result = calibrate(output, "low")
        digest = freeze_policy(self.path, output, binding=self.binding, evidence=result)
        raw = self.path.read_bytes()
        self.assertEqual(digest, sha256(raw).hexdigest())
        self.assertFalse(self.path.stat().st_mode & 0o077)
        self.assertNotIn(b"private-", raw)
        policy = load_policy(self.path, expected_sha256=digest, binding=self.binding)
        self.assertFalse(policy.disabled)
        self.assertEqual(policy.cutoff, .82)
        with self.assertRaises(FileExistsError):
            freeze_policy(self.path, output, binding=self.binding)
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(digest, freeze_policy(self.path.with_suffix(".second"), output,
                                               binding=self.binding))

    def test_disabled_and_high(self):
        for reason in ("no_exposure", "no_events", "no_feasible_cutoff", "no_detections"):
            with self.subTest(reason=reason):
                path = self.path.with_name(reason)
                output, pin = synthetic(reason, "high")
                binding = replace(self.binding, direction="high", budget=1, validation_input_digest=pin)
                digest = freeze_policy(path, output, binding=binding)
                policy = load_policy(path, expected_sha256=digest, binding=binding)
                self.assertTrue(policy.disabled)
                self.assertIsNone(policy.cutoff)
                self.assertEqual(policy.reason, reason)

    def test_binding_pins(self):
        digest = freeze_policy(self.path, self.output, binding=self.binding)
        for k, v in dict(package_sha256="1"*64, checkpoint_sha256="2"*64,
                         validation_input_digest="3"*64, split_digest="4"*64,
                         selected_update=101, direction="high", budget=.25).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                load_policy(self.path, expected_sha256=digest, binding=replace(self.binding, **{k:v}))
        for change in (dict(selected_update=True), dict(selected_update=0), dict(budget=True),
                       dict(budget=.3), dict(checkpoint_sha256="short"), dict(direction="both")):
            with self.assertRaises(ValueError):
                replace(self.binding, **change)
        with self.assertRaises(ValueError):
            load_policy(self.path, expected_sha256="9"*64, binding=self.binding)
        self.path.write_bytes(self.path.read_bytes() + b" ")
        for pin in (digest, sha256(self.path.read_bytes()).hexdigest()):
            with self.assertRaises(ValueError):
                load_policy(self.path, expected_sha256=pin, binding=self.binding)

    def test_inputs_and_scores_must_match_the_inference_pass(self):
        # A real pin for the same participants with fewer origins cannot be
        # substituted. Nor can a hand-built output inherit the complete pin.
        sample_pin = _validation_digest(timing_validation(validation()))
        self.assertNotEqual(self.pin, sample_pin)
        with self.assertRaises(ValueError):
            freeze_policy(self.path, self.output,
                          binding=replace(self.binding, validation_input_digest=sample_pin))
        key = ("head", "low")
        output, pin = synthetic()
        self.assertEqual(pin, self.pin)
        rows = output.visits[key]
        fabricated = ValidationOutput({}, [], output.visits, None)
        for item in (fabricated, replace(output, visits=output.visits.copy())):
            with self.assertRaises(ValueError):
                freeze_policy(self.path, item, binding=self.binding)
        index = next(i for i, (_, v) in enumerate(rows) if v.cohort == "Ohio")
        group, visit = rows[index]
        for change in ("group", "scores", "support"):
            scores = visit.scores.copy()
            if change != "group":
                scores[np.flatnonzero(np.isfinite(scores))[0]] = .99 if change == "scores" else np.nan
            rows[index] = ("type2_insulin" if change == "group" else group, replace(visit, scores=scores))
            with self.subTest(change=change), self.assertRaises(ValueError):
                freeze_policy(self.path, output, binding=self.binding)
        rows[index] = (group, visit)
        rows.reverse()
        with self.assertRaises(ValueError):
            calibrate(output, "low")
        self.assertFalse(self.path.exists())

    def test_pre_support_policies_require_new_calibration(self):
        freeze_policy(self.path, self.output, binding=self.binding)
        for old in ("validation-head-5min-v1", "validation-head-5min-v2"):
            doc = json.loads(self.path.read_bytes())
            doc["schema"] = old
            raw = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
            self.path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "Re-freeze"):
                load_policy(self.path, expected_sha256=sha256(raw).hexdigest(), binding=self.binding)

    def test_reject_contamination_and_stale_report(self):
        output = self.output
        key = ("head", "low")
        rows = output.visits[key]
        bad = [replace(output, scenario="no_events"), replace(output, visits={key: rows[:-1]})]
        for change in (dict(partition="test"), dict(scenario="no_meals"), dict(cadence_minutes=15)):
            group, visit = rows[0]
            bad.append(replace(output, visits={key: [(group, replace(visit, **change)), *rows[1:]]}))
        for item in bad:
            with self.assertRaises(ValueError):
                freeze_policy(self.path, item, binding=self.binding)
        with self.assertRaises(ValueError):
            freeze_policy(self.path, output, binding=self.binding,
                          evidence=calibrate(synthetic("no_events")[0], "low"))
        self.assertFalse(self.path.exists())

    def test_forged_evidence_even_with_recomputed_digest(self):
        for case in ("on", "no_detections"):
            path = self.path.with_name(case)
            output, pin = synthetic(case)
            binding = replace(self.binding, validation_input_digest=pin)
            freeze_policy(path, output, binding=binding)
            raw = path.read_bytes()
            for mutate in (
                    lambda e: e["candidates"].pop(),
                    lambda e: e["candidates"][7].update(threshold=.06),
                    lambda e: e["candidates"][5]["cohorts"].pop("Ohio"),
                    lambda e: e["candidates"][4].update(false_per_day=1.1),
                    lambda e: e["candidates"][0].update(feasible=True),
                    lambda e: e.update(selected=e["candidates"][80]),
                    lambda e: e.update(reason="no_events"),
                    lambda e: e.update(disabled=not e["disabled"]),
                    lambda e: e.update(unexpected="private-person")):
                doc = json.loads(raw)
                mutate(doc["evidence"])
                altered = (json.dumps(doc, sort_keys=True, separators=(",", ":"))+"\n").encode()
                path.write_bytes(altered)
                with self.assertRaises(ValueError):
                    load_policy(path, expected_sha256=sha256(altered).hexdigest(), binding=binding)


if __name__ == "__main__":
    unittest.main()
