"""Synthetic private policy round trips and independent evidence tampering."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from trainers.alarm_policy import PolicyBinding, freeze_policy, load_policy
from trainers.native_events import MINUTE
from trainers.validation_predictions import PRIMARY, ValidationOutput, calibrate
from trainers.validation_threshold import Visit


def synthetic(case="on", direction="low"):
    t = np.arange(60, dtype=np.int64) * 5 * MINUTE
    y = np.full(len(t), 100.)
    p = np.zeros(len(t))
    if case != "no_events":
        y[16:19] = 60 if direction == "low" else 190
        p[16:19] = np.nan
    if case == "on":
        p[10] = .82
        p[35] = .4
    elif case == "no_exposure":
        p[:] = np.nan
    elif case == "no_feasible_cutoff":
        p[35] = 1.
    rows = [("type2_insulin" if name.startswith("Tidepool") else "type1",
             Visit("validation", name, "private-person", "private-visit", t, y, p, 5))
            for name in sorted(PRIMARY)]
    return ValidationOutput({}, [], {("head", direction): rows}, None)


class AlarmPolicyTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "alarm.json"
        self.binding = PolicyBinding("a"*64, "b"*64, "c"*64, "d"*64, 100, "low", .5)

    def test_round_trip_and_no_overwrite(self):
        output = synthetic()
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
            freeze_policy(self.path, synthetic("no_events"), binding=self.binding)
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(digest, freeze_policy(self.path.with_suffix(".second"), output,
                                               binding=self.binding))

    def test_disabled_and_high(self):
        for reason in ("no_exposure", "no_events", "no_feasible_cutoff", "no_detections"):
            with self.subTest(reason=reason):
                path = self.path.with_name(reason)
                binding = replace(self.binding, direction="high", budget=1)
                digest = freeze_policy(path, synthetic(reason, "high"), binding=binding)
                policy = load_policy(path, expected_sha256=digest, binding=binding)
                self.assertTrue(policy.disabled)
                self.assertIsNone(policy.cutoff)
                self.assertEqual(policy.reason, reason)

    def test_binding_pins(self):
        digest = freeze_policy(self.path, synthetic(), binding=self.binding)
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

    def test_reject_contamination_and_stale_report(self):
        output = synthetic()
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
                          evidence=calibrate(synthetic("no_events"), "low"))
        self.assertFalse(self.path.exists())

    def test_forged_evidence_even_with_recomputed_digest(self):
        for case in ("on", "no_detections"):
            path = self.path.with_name(case)
            freeze_policy(path, synthetic(case), binding=self.binding)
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
                    load_policy(path, expected_sha256=sha256(altered).hexdigest(), binding=self.binding)


if __name__ == "__main__":
    unittest.main()
