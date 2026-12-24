"""Synthetic alarm support checks. No source files or trained models."""
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from pipeline.native_data import DEVELOPMENT
from trainers.alarm_support import (verify_validation_alarms, verify_outer_alarms,
                                    outer_alarm_report, _reference)
from trainers.frozen_calibration import calibrate_snapshot
from trainers.native_events import evaluate_events, MINUTE
from trainers.native_pilot import PLAN
from trainers.outer_forecasts import _OuterRows
from trainers.outer_alarms import score_outer_alarms
from trainers.alarm_reporting import alarm_report

if __package__:
    from . import test_outer_alarms as fixtures
else:
    import test_outer_alarms as fixtures
from trainers.validation_predictions import ValidationOutput, _visits
from trainers.verified_validation import VerifiedValidation, _validation_digest


def visit(name, role, positive=True):
    record = Recording(name, "private", "testing" if role == "test" else "v",
                       Path(), Clinical(name, "type1", True))
    times = pd.date_range("2020", periods=70, freq=f"{record.cadence}min")
    y = np.full(70, 105.)
    y[33:35] = [70., 180.]
    if positive:
        y[37:41], y[49:52] = 60., 190.
    return Series(record, role, pd.DataFrame(dict(timestamp=times, cbg=y)), Settings())


def data(series):
    stats = TrainingStats.from_state(dict(mean=[100., 1., 10.], scale=[10., 1., 5.],
                                          count=[100, 10, 10], tokens=["type1"]))
    return Windows(series, stats)


def output(windows, extra=False):
    y = np.full((len(windows), 24), 105., dtype="f")
    y[:, 11:14] = 65.
    heads = dict(low=np.full(len(y), .8), high=np.full(len(y), .25))
    visits = _visits(windows, y, heads, include_confirmation=extra)
    return ValidationOutput({}, [], visits, None)


def outer(role="test", direction="low", **flags):
    group = ([visit("Ohio2018", role), visit("Ohio2020", role, False)] if role == "test"
             else [visit("Shanghai_T1DM", role)])
    windows = data(group)
    rows = _OuterRows(windows, partition=role, settings=windows.cfg,
                      expected_cohorts={s.cohort for s in group}, expected_visits=[s.record.key for s in group])
    args = dict(partition=role, groups={"type1"}, direction=direction, cadence=group[0].record.cadence,
                expected_cohorts=rows.cohorts, **flags)
    forecasts = np.full((len(rows), 24), 105., dtype="f")
    forecasts[:, 11:14] = 65.
    arrays = dict(**fixtures.MODEL, forecasts=forecasts, low=np.full(len(rows), .95),
                  high=np.full(len(rows), .95))
    with TemporaryDirectory() as directory:
        policy = fixtures.policy(Path(directory), direction)
        signed = fixtures.signed(rows, arrays, policy)
        results = score_outer_alarms(rows, **signed, **flags)
    for name in ("expected_prediction_sha256", "expected_policy_sha256"):
        args[name] = signed[name]
    return rows, results, args


class ValidationSupport(unittest.TestCase):
    def setUp(self):
        names = ["Ohio2018" if c == "Ohio" else c for c in sorted(DEVELOPMENT)]
        self.val = data([visit(k, "validation") for k in names] + [visit("Ohio2020", "validation", False)])
        self.pin = _validation_digest(self.val)

    def check(self, out):
        verify_validation_alarms(self.val, out, validation_digest=self.pin)

    def test_visit_labels_eligibility_and_values(self):
        out = output(self.val)
        self.check(out)
        verify_validation_alarms(self.val, output(self.val, True), validation_digest=self.pin,
                                 include_confirmation=True)
        key = ("head", "low")
        group, v = out.visits[key][0]
        altered = v.scores.copy()
        finite = np.flatnonzero(np.isfinite(altered))
        altered[finite[0]], altered[0] = np.nan, .8
        high = out.visits["head", "high"][0][1]
        for change in (dict(partition="test"), dict(visit="other"), dict(person="other"),
                       dict(glucose=v.glucose + 1), dict(times_ns=v.times_ns + 1),
                       dict(scenario="no_meals"), dict(scores=altered), dict(scores=high.scores),
                       dict(scores=v.scores + .5)):
            out.visits[key][0] = group, replace(v, **change)
            with self.assertRaises(ValueError):
                self.check(out)
        out.visits[key][0] = "type2_unknown", v
        with self.assertRaises(ValueError):
            self.check(out)
        out.visits[key][0] = group, v
        out.visits["forecast", "low"][0] = group, v
        with self.assertRaises(ValueError):
            self.check(out)

    def test_common_omission_before_any_policy_write(self):
        out = output(self.val)
        for entries in out.visits.values():
            entries.pop()  # no events; Ohio remains represented
        verified = VerifiedValidation(self.val, "a"*64, "a"*64, self.pin)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            best = root/"best.pt"
            torch.save(dict(report={}), best)
            with patch("trainers.frozen_calibration._load_verified_snapshot"), \
                    patch("trainers.frozen_calibration.predict_validation", return_value=out), \
                    patch("trainers.frozen_calibration._replay_error", return_value={}), \
                    patch("trainers.frozen_calibration.freeze_policy") as write:
                with self.assertRaisesRegex(ValueError, "alarm support"):
                    calibrate_snapshot(root, verified, root/"policies", purpose="validation_frozen",
                                       plan=PLAN, latest_sha256="b"*64,
                                       best_sha256=sha256(best.read_bytes()).hexdigest(),
                                       package_sha256="c"*64, split="d"*64, inputs="a"*64,
                                       train_windows=10, validation_windows=len(self.val), update=4,
                                       best_update=3, validation_digest=self.pin)
                write.assert_not_called()
                self.assertFalse((root/"policies").exists())


class OuterSupport(unittest.TestCase):
    def test_parity_across_policies(self):
        for role, direction, strict, sensitivity in product(
                ("test", "holdout"), ("low", "high"), (True, False), (True, False)):
            rows, results, args = outer(role, direction, strict=strict, sensitivity=sensitivity)
            with patch("trainers.native_events.evaluate_events", side_effect=AssertionError):
                report = outer_alarm_report(rows, results, comparator="forecast_with_confirmation",
                                            **args, draws=8)
            self.assertNotIn("private", str(report))
            self.assertEqual(next(iter(report["cohorts"].values()))["a"]["visits"],
                             len(rows.data.series))

    def test_omitted_no_event_visit_and_wrong_arms(self):
        rows, results, args = outer()
        for change in (dict(direction="high"), dict(partition="holdout"), dict(cadence=15),
                       dict(groups={"type2_unknown"}), dict(strict=True), dict(sensitivity=True)):
            with self.assertRaises(ValueError):
                verify_outer_alarms(rows, results, **(args | change))
        for bad in ({"head": results["head"]}, results | {"forecast": results["head"]}):
            with self.assertRaises(ValueError):
                verify_outer_alarms(rows, bad, **args)
        for mapping in results.values():
            _, removed = mapping.popitem()
            self.assertFalse(removed.episodes)
        with patch("trainers.alarm_support.alarm_report") as report, self.assertRaises(ValueError):
            outer_alarm_report(rows, results, **args, comparator="forecast")
        report.assert_not_called()

    def test_common_reference_corruption(self):
        rows, results, args = outer()
        for change in (dict(reference_digest="a"*64), dict(eligible_onsets=()),
                       dict(exposure_ns=0), dict(opportunities=0), dict(issued=(37,))):
            bad = {arm: {k:replace(r, **change) for k, r in mapping.items()}
                   for arm, mapping in results.items()}
            with self.assertRaises(ValueError):
                verify_outer_alarms(rows, bad, **args)
        rows.data.series[0].values[3] += 1
        with self.assertRaises(ValueError):
            verify_outer_alarms(rows, results, **args)

    def test_swapped_labels_pins_and_identical_forecast_arms(self):
        rows, results, args = outer()
        for arm in ("head", "forecast_with_confirmation"):
            swapped = dict(results)
            swapped[arm], swapped["forecast"] = swapped["forecast"], swapped[arm]
            with self.assertRaises(ValueError):
                outer_alarm_report(rows, swapped, comparator="forecast", **args)
        for field in ("expected_prediction_sha256", "expected_policy_sha256"):
            with self.assertRaises(ValueError):
                verify_outer_alarms(rows, results, **dict(args, **{field: "e"*64}))
        # Even two arms with identical decisions retain different labels.
        rows, results, args = outer(direction="high")
        self.assertEqual(results["forecast"], results["forecast_with_confirmation"])
        results["forecast"], results["forecast_with_confirmation"] = (
            results["forecast_with_confirmation"], results["forecast"])
        with self.assertRaises(ValueError):
            verify_outer_alarms(rows, results, **args)

    def test_corrupted_hits_and_shared_exposure_never_aggregate(self):
        rows, results, args = outer()
        key = next(iter(results["head"]))
        event = results["head"][key]
        self.assertTrue(event.matches)
        clean = outer_alarm_report(rows, results, comparator="forecast", **args, draws=10)
        self.assertEqual(clean, alarm_report(results["head"], results["forecast"],
                                              expected_cohorts=rows.cohorts, draws=10))
        for change in (dict(matches=event.matches*2, lead_minutes=event.lead_minutes*2),
                       dict(matches=()), dict(matches=((37, 37),)), dict(matches=((0, 37),)),
                       dict(lead_minutes=(1.,)), dict(lead_minutes=(float("nan"),)),
                       dict(issued=event.issued*2), dict(scored=event.scored[:-1]),
                       dict(suppressed=-1), dict(exposure_ns=event.exposure_ns+1)):
            bad = results["head"] | {key: replace(event, **change)}
            with self.assertRaises(ValueError):
                outer_alarm_report(rows, results | {"head": bad}, comparator="forecast", **args)
            with self.assertRaises(ValueError):
                alarm_report(bad, bad, expected_cohorts=rows.cohorts, draws=10)

    def test_independent_replay_prefers_earliest_eligible_alarm(self):
        from trainers.alarm_support import _check_issues
        rows, results, args = outer()
        s = rows.data.series[0]
        _, opportunity, exposed = _reference(s, "low", 5, False, False)
        event = next(iter(results["head"].values()))
        self.assertEqual(event.matches, ((29, 37),))
        segments = np.zeros(len(s.times), dtype=int)
        for change in (dict(matches=event.matches*2), dict(matches=()), dict(lead_minutes=(1.,)),
                       dict(matches=((35, 37),), lead_minutes=(10.,)),
                       dict(issued=(23, 24), scored=(23, 24))):
            with self.assertRaises(ValueError):
                _check_issues(replace(event, **change), s.times, opportunity, exposed, segments)

    def test_irregular_and_short_segment_reference(self):
        rng = np.random.default_rng(4)
        for cadence, direction, strict, sensitivity in product(
                (5, 15), ("low", "high"), (True, False), (True, False)):
            t = np.cumsum(cadence*MINUTE + rng.choice([0, 1, 3*MINUTE], 480, p=[.85,.1,.05]))
            y = np.repeat(rng.choice([60., 70., 180., 190.], 96), 5)
            available = rng.random(len(t)) > .3
            s = SimpleNamespace(times=t, values=y, origins=t[available])
            fields, _, _ = _reference(s, direction, cadence, strict, sensitivity)
            mask = available & ((y >= 70) if direction == "low" else (y <= 180))
            result = evaluate_events(t, y, np.where(mask, .6, np.nan), direction=direction,
                                     cadence_minutes=cadence, threshold=.5, strict=strict,
                                     sensitivity=sensitivity)
            self.assertEqual(fields, {k: getattr(result, k) for k in fields})
