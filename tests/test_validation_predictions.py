"""End-to-end CPU tests of frozen validation summaries and score provenance."""
from dataclasses import replace
from functools import partial
import copy
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.windows import Series, Windows
from trainers.development_timing import timing_validation
from trainers.native import build, evaluate, on_device
from trainers.native_pilot import PLAN, synthetic
from trainers.paired_rmse import compare
from trainers.alarm_reporting import alarm_report
from trainers.validation_predictions import (predict_validation, forecast_flags, calibrate,
                                             score_visits)
from trainers.validation_perturbations import validation_view


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, pilot = synthetic(count=70)
        # The timing pilot deliberately trims both ends of its origin vector.
        # Build a short complete visit for the alarm tests instead.
        s = pilot.series[0]
        frame = pd.DataFrame(dict(timestamp=pd.to_datetime(s.times[:93]), cbg=110.))
        cls.val = Windows([Series(s.record, "validation", frame, s.cfg)], pilot.stats)
        cls.plan = replace(PLAN, token_size=16, encoder_layers=1)
        cls.model = build(cls.train, cls.plan).eval().requires_grad_(False)

    def test_native_forecasts_and_selection(self):
        y = np.full((3, 24), 120.)
        y[0, 9:12] = 181
        y[1, [2,5]] = 69
        y[2, :6] = [70,70,70,180,180,180]
        y[2, 12:] = 50
        np.testing.assert_equal(forecast_flags(y, 5)["high"], [True,False,False])
        np.testing.assert_equal(forecast_flags(y, 15)["high"], [False]*3)
        np.testing.assert_equal(forecast_flags(y, 5)["low"], [False]*3)
        np.testing.assert_equal(forecast_flags(y, 15)["low"], [False,True,False])
        with self.assertRaises(ValueError):
            forecast_flags(y[:,:6], 5)

    def test_loader_preserves_rng_and_canonical_order(self):
        expected = [(*s.record.key, int(t)) for s in self.val.series for t in s.origins]
        with torch.random.fork_rng(devices=[]):
            runs = []
            for _ in range(2):
                torch.rand(7)  # Start each pass from a different caller state.
                before = torch.get_rng_state()
                with patch("trainers.validation_predictions.on_device", wraps=on_device) as move:
                    result = predict_validation(self.model, self.val, expected={"Ohio"},
                                                batch_size=16, retain=True)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                seen = []
                for call in move.call_args_list:
                    batch = call.args[0]
                    seen.extend(zip(batch["dataset"], batch["person"], batch["visit"],
                                    batch["origin"].tolist()))
                self.assertEqual(seen, expected)
                runs.append(result.predictions)
            np.testing.assert_array_equal(*runs)

    def test_unlabelled_tail_requires_order_before_inference(self):
        # Two blocks separated by a gap. The final origin of each has no
        # future readings, but both still receive predictions and head scores.
        s = self.val.series[0]
        times = pd.to_datetime(s.times)
        frame = pd.DataFrame(dict(timestamp=times.append(times[:24] + pd.Timedelta(days=1)), cbg=110.))
        data = Windows([Series(s.record, "validation", frame, s.cfg)], self.val.stats)
        self.assertEqual(len(data) % 23, 2)
        for i in (len(data) - 2, len(data) - 1):
            self.assertTrue(np.isnan(data[i]["future"]).all())
        valid = predict_validation(self.model, data, expected={"Ohio"}, batch_size=23, retain=True)
        self.assertEqual(valid.predictions.shape, (len(data), 24))
        self.assertEqual(np.isfinite(valid.visits["head", "low"][0][1].scores).sum(), len(data))
        order = list(range(len(data)))
        order[-2:] = reversed(order[-2:])
        loader = partial(torch.utils.data.DataLoader, sampler=order)
        for alarms, retain in ((True, False), (False, True)):
            with self.subTest(alarms=alarms), patch("trainers.validation_predictions.DataLoader", loader):
                with patch("trainers.validation_predictions.on_device", wraps=on_device) as move:
                    with self.assertRaises(ValueError):
                        predict_validation(self.model, data, expected={"Ohio"}, batch_size=23,
                                           alarms=alarms, retain=retain)
                    self.assertEqual(move.call_count, len(data) // 23)

    def test_equal_timestamps_across_visits_cannot_be_exchanged(self):
        first = self.val.series[0]
        second = copy.copy(first)
        second.record = replace(first.record, visit="second")
        second.values = first.values + 20.
        data = Windows([first, second], self.val.stats)
        # The canonical batch crosses the visit boundary.
        kw = dict(expected={"Ohio"}, batch_size=16, retain=True)
        valid = predict_validation(self.model, data, **kw)
        self.assertEqual(len(valid.visits["head", "high"]), 2)
        order = list(range(len(data)))
        boundary = len(first.origins)
        order[0], order[boundary] = order[boundary], order[0]
        loader = partial(torch.utils.data.DataLoader, sampler=order)
        with patch("trainers.validation_predictions.DataLoader", loader):
            with patch("trainers.validation_predictions.on_device", wraps=on_device) as move:
                with self.assertRaises(ValueError):
                    predict_validation(self.model, data, **kw)
                move.assert_not_called()

    def test_retained_points_match_alarm_pass(self):
        defaults = dict(expected={"Ohio"}, batch_size=16)
        original = predict_validation(self.model, self.val, **defaults)
        self.assertIsNone(original.predictions)
        for alarms in (False, True):
            kept = predict_validation(self.model, self.val, retain=True, alarms=alarms, **defaults)
            self.assertEqual(original.report, kept.report)
            self.assertEqual(original.participants, kept.participants)
            self.assertEqual(kept.predictions.shape, (len(self.val), 24))
            self.assertFalse(kept.predictions.flags.writeable)
            if alarms:
                np.testing.assert_array_equal(kept.predictions, other)
            else:
                other = kept.predictions
        with self.assertRaises(ValueError):
            predict_validation(self.model, self.val, retain=1, **defaults)

    def test_exact_unpacked_score_and_supported_origins(self):
        expected = evaluate(self.model, self.val, 16, expected={"Ohio"})
        result = predict_validation(self.model, self.val, expected={"Ohio"}, batch_size=16)
        self.assertEqual(result.report, expected)
        self.assertEqual(len(result.participants), 3)
        self.assertEqual(set(result.visits), {(s,d) for s in ("head","forecast") for d in ("low","high")})
        for (kind, direction), rows in result.visits.items():
            group, visit = rows[0]
            self.assertEqual(group, "type1")
            available = np.isin(visit.times_ns, self.val.series[0].origins)
            available &= (visit.glucose >= 70 if direction == "low" else visit.glucose <= 180)
            np.testing.assert_equal(np.isfinite(visit.scores), available)
        with patch("trainers.validation_predictions.PRIMARY", {"Ohio"}):
            report = calibrate(result, "high")
            self.assertEqual(len(report["candidates"]), 101)
        policy = dict(direction="high", groups={"type1"}, cadence=5)
        off = list(score_visits(result, source="head", **policy))
        binary = list(score_visits(result, source="forecast", **policy))
        self.assertFalse(off[0][1].issued)
        rates = alarm_report(off, binary, expected_cohorts={"Ohio"}, draws=10)
        self.assertEqual(rates["cohorts"]["Ohio"]["a"]["issued"],0)
        with self.assertRaises(ValueError):
            list(score_visits(result, source="forecast", cutoff=.5, **policy))

    def test_no_hidden_calibration_and_common_masks(self):
        view = validation_view(self.val, "cgm_outage_30")
        with self.assertRaises(ValueError):
            predict_validation(self.model, Windows(view.series, view.stats), expected={"Ohio"})
        original = predict_validation(self.model, self.val, expected={"Ohio"}, alarms=False)
        altered = predict_validation(self.model, view, expected={"Ohio"})
        cmp = compare(original.participants, altered.participants, expected_cohorts={"Ohio"}, draws=10)
        self.assertEqual(cmp["cohorts"]["Ohio"]["windows"], [64, 58, 46])
        self.assertEqual(original.visits, {})
        with self.assertRaises(ValueError):
            calibrate(altered, "high")

    def test_unmarked_subsets_cannot_supply_alarm_scores(self):
        stride = copy.deepcopy(self.val.series[0])
        stride.cfg = replace(stride.cfg, stride=12)
        stride.origins = stride._origins()
        for data in (timing_validation(self.val), Windows([stride], self.val.stats)):
            with self.subTest(stride=data.cfg.stride):
                with patch("trainers.validation_predictions.forward") as run:
                    with self.assertRaisesRegex(ValueError, "complete stride-one"):
                        predict_validation(self.model, data, expected={"Ohio"})
                    run.assert_not_called()
                # Forecast-only comparisons need no warning calibration.
                output = predict_validation(self.model, data, expected={"Ohio"}, alarms=False)
                self.assertFalse(output.visits)
                with self.assertRaises(ValueError):
                    calibrate(output, "low")

    def test_untrained_heads_and_training_inputs_rejected(self):
        no = build(self.train,replace(self.plan,optimize_alarms=False)).eval().requires_grad_(False)
        result = predict_validation(no, self.val, expected={"Ohio"})
        self.assertIsNone(result.report["alarm_bce"])
        self.assertNotIn(("head","low"),result.visits)
        with self.assertRaises(ValueError):
            calibrate(result,"low")
        for bad in [self.train, copy.copy(self.val)]:
            if bad is not self.train:
                bad.partition = "test"
            with self.assertRaises(ValueError):
                predict_validation(self.model,bad,expected={"Ohio"})
        with self.assertRaises(ValueError):
            predict_validation(no.train(),self.val,expected={"Ohio"})

    def test_channels_and_threshold_equality(self):
        def fake(model,batch):
            n = len(batch["x"])
            return (None, torch.zeros(n,24), torch.zeros(n,1), torch.full((n,1),-10.))
        with patch("trainers.validation_predictions.forward", side_effect=fake):
            p = predict_validation(self.model,self.val,expected={"Ohio"})
        high, low = [p.visits["head",d][0][1].scores for d in ("high","low")]
        self.assertTrue((high[np.isfinite(high)] == .5).all())
        self.assertTrue((low[np.isfinite(low)] < .001).all())
        args = dict(groups={"type1"},cadence=5,direction="high",source="head")
        self.assertTrue(list(score_visits(p,cutoff=.5,**args))[0][1].issued)
        self.assertFalse(list(score_visits(p,cutoff=.51,**args))[0][1].issued)


    def test_no_warning_after_current_excursion_or_calibration_on_shift(self):
        from trainers.validation_predictions import _visits
        from trainers.event_sweep import select_threshold
        from trainers.validation_threshold import select_threshold as slow
        data = validation_view(self.val, "meal_delay_60")
        s = data.series[0]
        s.values = s.values.copy()
        s.values[s.times.searchsorted(s.origins[:4])] = [69.,70.,180.,181.]
        heads = {d:np.ones(len(data)) for d in ("high","low")}
        rows = _visits(data, np.full((len(data),24),100.), heads)
        for d, expected in (("high",[True,True,True,False]),("low",[False,True,True,True])):
            row = rows["head",d][0][1]
            np.testing.assert_equal(np.isfinite(row.scores[s.times.searchsorted(s.origins[:4])]),expected)
            for method in (select_threshold, slow):
                with self.assertRaises(ValueError):
                    method([row],direction=d,thresholds=[.5],false_alerts_per_day=.5,
                           expected_cohorts={"Ohio"})

    def test_late_confirmation_depends_on_predictions_only(self):
        for cadence, strides in ((5, [11,12,13]), (15, [11,14])):
            y = np.full((4,24), 100.)
            y[0,strides] = 65.
            y[1,strides] = 190.
            y[2,12:] = 65.
            y[3,strides[:-1]] = 65.
            primary = forecast_flags(y, cadence)
            self.assertFalse(primary["low"].any() or primary["high"].any())
            aligned = forecast_flags(y, cadence, allow_late_confirmation=True)
            np.testing.assert_equal(aligned["low"], [True,False,False,False])
            np.testing.assert_equal(aligned["high"], [False,True,False,False])
        out = predict_validation(self.model, self.val, expected={s.cohort for s in self.val.series},
                                 include_confirmation=True)
        for direction in ("low","high"):
            old = out.visits["forecast",direction]
            new = out.visits["forecast_with_confirmation",direction]
            self.assertEqual(len(old), len(new))
            for (_, a), (_, b) in zip(old, new):
                np.testing.assert_equal(np.isfinite(a.scores), np.isfinite(b.scores))
                self.assertFalse(np.any(a.scores > b.scores))
            with self.assertRaises(ValueError):
                list(score_visits(out, source="forecast_with_confirmation", direction=direction,
                                  cutoff=.5, groups=["type1"], cadence=5))
