"""Generated episodes and separately generated validation policies. CPU only."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.alarm_policy import PolicyBinding, freeze_policy, load_policy
from trainers.alarm_reporting import alarm_report
from trainers.alarm_support import outer_alarm_report
from trainers.outer_alarms import _score_context, alarm_prediction_digest, score_outer_alarms
from trainers.outer_forecasts import _OuterRows
from trainers.validation_predictions import ValidationOutput, _visits, score_visits

if __package__:
    from .test_alarm_policy import synthetic
else:
    from test_alarm_policy import synthetic


MODEL = dict(package_sha256="a"*64, checkpoint_sha256="b"*64,
             selected_update=100, split_digest="d"*64)


def policy(root, direction, disabled=False):
    # Calibrate on complete generated development visits, independent of every
    # outer episode. The fixture supplies its own pre-inference validation pin.
    output, digest = synthetic("no_events" if disabled else "on", direction)
    binding = PolicyBinding(**MODEL, validation_input_digest=digest, direction=direction, budget=.5)
    path = root / (direction + str(disabled))
    pin = freeze_policy(path, output, binding=binding)
    return dict(policy_path=path, expected_policy_sha256=pin, binding=binding, direction=direction,
                budget=.5, groups={"type1"})


def episode(name, role, direction, jitter=False):
    visit = "testing" if name.startswith("Ohio") else "private-visit"
    record = Recording(name, "private-person", visit, Path(), Clinical(name, "type1"))
    times = pd.date_range("2022", periods=90, freq=f"{record.cadence}min")
    f = pd.DataFrame(dict(timestamp=times, cbg=110.))
    if jitter:
        f.loc[35, "timestamp"] += pd.Timedelta(seconds=60)
    f.loc[42:44, "cbg"] = 60 if direction == "low" else 190
    return Series(record, role, f, Settings(steps=48))


def inputs(direction="low", slow=False, jitter=False, reverse=False):
    role = "holdout" if slow else "test"
    names = ["Shanghai_T1DM"] if slow else ["Ohio2018", "Ohio2020"]
    series = [episode(name, role, direction, jitter) for name in names]
    if reverse:
        series.reverse()
    stats = TrainingStats.from_state(dict(mean=[100., 1., 1.], scale=[10., 1., 2.],
                                          count=[100, 10, 10], tokens=["type1"]))
    data = Windows(series, stats)
    rows = _OuterRows(data, partition=role, settings=data.cfg,
                      expected_cohorts={s.cohort for s in series},
                      expected_visits=[s.record.key for s in series])
    forecasts = np.full((len(rows), 24), 110., dtype=np.float32)
    scores = dict(low=np.zeros(len(rows)), high=np.zeros(len(rows)))
    offset = 0
    for s in series:
        ix = s.times.searchsorted(s.origins)
        start = 38 if slow else 30
        i = offset + np.flatnonzero(ix == start)[0]
        scores[direction][i] = .82
        # Issue at +60 forecast onset requires confirmation beyond one hour.
        forecasts[i, 11:15] = 60 if direction == "low" else 190
        # Pending onset, confirmed active and first recovery reading.
        scores[direction][offset + np.flatnonzero((ix >= 42) & (ix <= 45))] = 1.
        offset += len(ix)
    return rows, dict(**MODEL, forecasts=forecasts, **scores)


def signed(rows, arrays, pins):
    prediction = alarm_prediction_digest(
        rows, **arrays, validation_input_digest=pins["binding"].validation_input_digest)
    return dict(**arrays, **pins, cadence=rows.data.series[0].record.cadence,
                expected_prediction_sha256=prediction)


class OuterAlarmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.pins = {d: policy(root, d) for d in ("low", "high")}
        cls.off = policy(root, "low", disabled=True)

    def test_shared_causal_rules_and_private_pairing(self):
        for direction, pins in self.pins.items():
            policy = load_policy(pins["policy_path"], expected_sha256=pins["expected_policy_sha256"],
                                 binding=pins["binding"])
            self.assertFalse(policy.disabled)
            self.assertEqual(policy.cutoff, .82)
            for slow in (False, True):
                rows, arrays = inputs(direction, slow)
                with patch("trainers.validation_predictions.select_threshold", side_effect=AssertionError):
                    out = score_outer_alarms(rows, **signed(rows, arrays, self.pins[direction]))
                self.assertEqual(len(out["head"]), 1 if slow else 2)
                for key, event in out["head"].items():
                    issue = 38 if slow else 30
                    self.assertEqual(event.issued, (issue,))
                    self.assertEqual(event.matches, ((issue, 42),))
                    self.assertEqual(event.lead_minutes, (60.,))
                    self.assertFalse(out["forecast"][key].issued)
                    self.assertEqual(out["forecast_with_confirmation"][key].matches, event.matches)
                report = alarm_report(out["head"], out["forecast"], expected_cohorts=rows.cohorts,
                                      draws=10)
                raw = json.dumps(report, allow_nan=False)
                for secret in ("private-person", "private-visit", "testing", event.reference_digest):
                    self.assertNotIn(secret, raw)

    def test_validation_reference_parity_and_flags(self):
        for slow in (False, True):
            rows, arrays = inputs(slow=slow, jitter=True)
            validation = Windows([episode("AI4Food" if slow else s.record.dataset, "validation", "low", True)
                                  for s in rows.data.series], rows.data.stats)
            heads = {d: arrays[d] for d in self.pins}
            visits = _visits(validation, arrays["forecasts"], heads, include_confirmation=True)
            reference = ValidationOutput({}, [], visits, None)
            args = signed(rows, arrays, self.pins["low"])
            for strict in (False, True):
                for sensitivity in (False, True):
                    opts = dict(strict=strict, sensitivity=sensitivity)
                    results = score_outer_alarms(rows, **args, **opts)
                    for source, actual in results.items():
                        ref = dict(score_visits(reference, source=source, direction="low", groups={"type1"},
                                                cadence=args["cadence"], **opts,
                                                cutoff=.82 if source == "head" else None))
                        # Different source names at 15 minutes. Compare the single
                        # generated episode without relabelling a holdout as validation.
                        if slow:
                            self.assertEqual((len(ref), len(actual)), (1, 1))
                            ref = dict(zip(actual, ref.values()))
                        self.assertEqual(ref, actual)
                        for k, v in actual.items():
                            self.assertEqual(v.reference_digest, ref[k].reference_digest)
                            self.assertEqual(v.segments, 3 if strict else 1)
                            if sensitivity and not slow:
                                self.assertFalse(v.episodes)

    def test_cannot_calibrate_outer_scores(self):
        for slow in (False, True):
            rows, arrays = inputs(slow=slow)
            visits = _visits(rows.data, arrays["forecasts"], {d: arrays[d] for d in self.pins})
            self.assertTrue(all(v.partition == rows.partition for _, v in visits["head", "low"]))
            wrapped = ValidationOutput({}, [], visits, None)
            with self.assertRaises(ValueError):
                freeze_policy(self.off["policy_path"].with_name("forbidden"), wrapped,
                              binding=self.off["binding"])
            with self.assertRaises(ValueError):
                list(score_visits(wrapped, source="head", direction="low", groups={"type1"},
                                  cadence=15 if slow else 5, cutoff=.82))

    def test_disabled_preserves_exposure(self):
        policy = load_policy(self.off["policy_path"], expected_sha256=self.off["expected_policy_sha256"],
                             binding=self.off["binding"])
        self.assertTrue(policy.disabled)
        self.assertEqual(policy.reason, "no_events")
        self.assertIsNone(policy.cutoff)
        rows, arrays = inputs()
        arrays["low"][:] = 1.
        result = score_outer_alarms(rows, **signed(rows, arrays, self.off))
        for k, event in result["head"].items():
            self.assertFalse(event.issued)
            self.assertGreater(event.exposure_ns, 0)
            self.assertEqual(event.exposure_ns, result["forecast"][k].exposure_ns)
            self.assertEqual(event.eligible_onsets, (42,))

    def test_swapped_complete_policy_cannot_change_validation_population(self):
        rows, arrays = inputs()
        args = signed(rows, arrays, self.pins["low"])
        # The alternate policy is genuine. Its binding differs only in the
        # validation inputs, and we retain the original inference pin.
        other = self.off["binding"]
        self.assertNotEqual(args["binding"].validation_input_digest, other.validation_input_digest)
        self.assertEqual(replace(args["binding"], validation_input_digest=other.validation_input_digest),
                         other)
        swapped = args | self.off
        self.assertEqual(swapped["expected_prediction_sha256"], args["expected_prediction_sha256"])
        with self.assertRaises(ValueError):
            score_outer_alarms(rows, **swapped)

    def test_report_rejects_legacy_event_receipts(self):
        rows, arrays = inputs()
        args = signed(rows, arrays, self.pins["low"])
        result = score_outer_alarms(rows, **args)
        prediction = args["expected_prediction_sha256"]
        policy = args["expected_policy_sha256"]
        context = _score_context(rows, args["groups"], prediction, policy)
        key, event = next(iter(result["head"].items()))
        payload = [context, key, "head", event._receipt]
        raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        legacy = sha256(b"outer-alarm-event-v1\0" + raw).hexdigest()
        result["head"][key] = replace(event, _outer_digest=legacy)
        with self.assertRaises(ValueError):
            outer_alarm_report(rows, result, comparator="forecast", partition=rows.partition,
                               direction="low", groups=args["groups"], cadence=args["cadence"],
                               expected_cohorts=rows.cohorts, expected_policy_sha256=policy,
                               expected_prediction_sha256=prediction, draws=10)

    def test_one_prediction_pin_supports_both_directions_and_all_budgets(self):
        rows, arrays = inputs()
        args = signed(rows, arrays, self.pins["low"])
        output, digest = synthetic("on", "low")
        self.assertEqual(digest, args["binding"].validation_input_digest)
        with TemporaryDirectory() as directory:
            for direction in ("low", "high"):
                for budget in (.25, .5, 1.):
                    with self.subTest(direction=direction, budget=budget):
                        binding = replace(args["binding"], direction=direction, budget=budget)
                        path = Path(directory) / f"{direction}-{budget}"
                        pin = freeze_policy(path, output, binding=binding)
                        updated = dict(args, binding=binding, direction=direction, budget=budget,
                                       policy_path=path, expected_policy_sha256=pin)
                        result = score_outer_alarms(rows, **updated)
                        report = outer_alarm_report(
                            rows, result, comparator="forecast", partition=rows.partition,
                            direction=direction, groups=args["groups"], cadence=args["cadence"],
                            expected_cohorts=rows.cohorts, expected_policy_sha256=pin,
                            expected_prediction_sha256=args["expected_prediction_sha256"], draws=10)
                        # Both visits contain a low episode. No high episodes
                        # occurred in this run's validation or outer visits.
                        self.assertEqual(report["cohorts"]["Ohio"]["a"]["matched"],
                                         2 if direction == "low" else 0)

    def test_bad_or_swapped_pins(self):
        rows, arrays = inputs()
        args = signed(rows, arrays, self.pins["low"])
        for key in ("binding", "expected_policy_sha256", "expected_prediction_sha256", *MODEL):
            with self.subTest(key=key), self.assertRaises(TypeError):
                score_outer_alarms(rows, **{k:v for k,v in args.items() if k != key})
        for bad in (dict(package_sha256="e"*64), dict(checkpoint_sha256="e"*64),
                    dict(split_digest="e"*64), dict(selected_update=101), dict(budget=.25),
                    dict(direction="high"), dict(expected_prediction_sha256="a"*64),
                    dict(expected_policy_sha256=self.pins["high"]["expected_policy_sha256"]),
                    dict(binding=replace(args["binding"], validation_input_digest="f"*64)),
                    dict(policy_path=self.pins["high"]["policy_path"]),
                    dict(low=arrays["high"], high=arrays["low"]),
                    dict(forecasts=arrays["forecasts"][::-1]), dict(groups={"type2_insulin"})):
            with self.assertRaises(ValueError):
                score_outer_alarms(rows, **(args | bad))
        with self.assertRaises(ValueError):
            score_outer_alarms(inputs(reverse=True)[0], **args)

    def test_support_and_malformed_predictions(self):
        rows, arrays = inputs()
        with self.assertRaises(TypeError):
            alarm_prediction_digest(rows, **arrays)
        digest = self.pins["low"]["binding"].validation_input_digest
        arrays_with_pin = dict(arrays, validation_input_digest=digest)
        for bad in (dict(validation_input_digest="short"), dict(validation_input_digest=None),
                    dict(low=arrays["low"][:-1]), dict(high=arrays["high"][:, None]),
                    dict(high=arrays["high"] + 2.), dict(low=arrays["low"] * np.nan),
                    dict(forecasts=arrays["forecasts"][:, :-1]),
                    dict(forecasts=arrays["forecasts"] * np.nan)):
            with self.assertRaises(ValueError):
                alarm_prediction_digest(rows, **(arrays_with_pin | bad))
        args = signed(rows, arrays, self.pins["low"])
        with patch.object(rows.data.series[0], "scenario", "no_events", create=True):
            with self.assertRaises(ValueError):
                score_outer_alarms(rows, **args)
        with patch.object(rows, "partition", "validation"):
            with self.assertRaises(ValueError):
                score_outer_alarms(rows, **args)


if __name__ == "__main__":
    unittest.main()
