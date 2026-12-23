"""Generated counterfactuals for the frozen development windows. No files read."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from data.clinical import baseline
from data.partitions import assign, temporal_split
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.linear_batches import glucose_batches
from trainers.native_metrics import alarm_losses


ZERO = pd.Timestamp("2024-01-02")
SECOND = pd.Timedelta(seconds=1)
SLOW = ("AI4Food", "Shanghai_T2DM")


def recording(name):
    return Recording(name, "1", "source", Path("unused"), baseline(name, {}))


def frame(minutes=15):
    offsets = np.arange(-120, 121, minutes)
    return pd.DataFrame(dict(timestamp=ZERO + pd.to_timedelta(offsets, unit="min"),
                             cbg=120. + offsets / 2))


def series(name, rows, role="validation"):
    return Series(recording(name), role, rows, Settings())


class OriginBoundaryTests(unittest.TestCase):
    def test_forecast_prefix_and_one_second_future_reading(self):
        for name in (*SLOW, "Ohio2018"):
            f = frame(recording(name).cadence)
            stats = TrainingStats([series(name, f, "train")])
            prefix = f[f.timestamp <= ZERO]
            # An extra reading a second after issue must never replace the origin.
            changed = pd.concat([f, pd.DataFrame(dict(timestamp=[ZERO + SECOND], cbg=[490.]))])
            changed.loc[changed.timestamp > ZERO, "cbg"] = 490.
            rows = []
            for g in (prefix, f, changed):
                s = series(name, g)
                i, = np.flatnonzero(s.origins == ZERO.value)
                w = Windows([s], stats)
                item = w[i]
                rows.append(item)
                fast = next(glucose_batches(w, 64))
                np.testing.assert_equal(fast["x"][i, :, 0].numpy(), item["x"][-24:, 0])
                np.testing.assert_equal(fast["future"][i].numpy(), item["future"])
            for key in ("x", "observed", "target", "masked", "padding", "interpolated", "metadata"):
                for other in rows[1:]:
                    np.testing.assert_equal(rows[0][key], other[key])
            self.assertTrue(np.isnan(rows[0]["future"]).all())
            self.assertEqual(rows[1]["future"][5], 135.)
            self.assertEqual(rows[2]["future"][5], 490.)

    def test_eight_readings_eligible_older_anchor_changes_only_oldest_linear_lags(self):
        for name in SLOW:
            f = frame()
            stats = TrainingStats([series(name, f, "train")])
            histories = []
            for sec in (-120, -121):
                g = f.copy()
                g.loc[0, "timestamp"] += sec * SECOND
                s = series(name, g)
                self.assertIn(ZERO.value, s.origins)
                w = Windows([s], stats)
                fast = next(glucose_batches(w, 64))
                i, = np.flatnonzero(s.origins == ZERO.value)
                lags = w[i]["x"][-24:, 0]
                np.testing.assert_equal(lags, fast["x"][i, :, 0].numpy())
                histories.append(lags)
            np.testing.assert_equal(histories[0][2:], histories[1][2:])
            self.assertTrue((histories[0][:2] != -9).all())
            self.assertTrue((histories[1][:2] == -9).all())

    def test_one_second_eligibility_and_label_edges(self):
        for name in SLOW:
            for sign in (-1, 1):
                for shift in (120, 121):
                    f = frame()
                    f.loc[[7, 10, 12, 16], "timestamp"] += sign * shift * SECOND
                    s = series(name, f)
                    self.assertEqual(ZERO.value in s.origins, shift == 120)
                    y, offsets = s.targets(ZERO.value)
                    for slot in (5, 11, 23):
                        self.assertEqual(np.isfinite(y[slot]), shift == 120)
                        if shift == 120:
                            self.assertEqual(offsets[slot], sign * shift)
                    self.assertTrue(np.isnan(y.reshape(-1, 3)[:, :2]).all())

    def test_nominal_hour_and_sparse_soft_alarm_label(self):
        for name in SLOW:
            f = frame()
            f.loc[[11, 12], "cbg"] = 65.
            f.loc[12, "timestamp"] += SECOND
            y, offsets = series(name, f).targets(ZERO.value)
            self.assertEqual(offsets[11], 1)
            np.testing.assert_equal(np.flatnonzero(np.isfinite(y)), np.arange(2, 24, 3))
            # Two consecutive native lows yield a 2/4 soft target, even
            # though the second measurement is one second after the hour.
            score = torch.tensor([1.])
            loss = alarm_losses(score, torch.tensor(y[None]), high=False)
            torch.testing.assert_close(loss, torch.nn.functional.softplus(score) - .5)

    def test_one_second_clinical_and_event_availability(self):
        f = frame()
        f["available_at"] = f.timestamp
        f["bolus"] = np.nan
        r = recording("Shanghai_T2DM")
        for delta in (0, 1):
            at = ZERO + delta * SECOND
            clinical = replace(r.clinical, available_at=at, age=44.)
            f.loc[17] = dict(timestamp=ZERO-SECOND, cbg=np.nan, available_at=at, bolus=2.)
            s = Series(replace(r, clinical=clinical), "validation", f, Settings())
            x = s.inputs(ZERO.value, np.zeros((2280, 3), bool))[0]
            self.assertEqual(np.isfinite(x[-1, 1]), delta == 0)
            self.assertEqual(clinical.tokens(ZERO)["age"], 44. if delta == 0 else -1.)

    def test_train_boundary_cannot_borrow_validation_target_or_late_event(self):
        f = frame(5)
        f["available_at"] = f.timestamp
        f["bolus"] = np.nan
        f.loc[len(f)] = dict(timestamp=ZERO, available_at=ZERO+SECOND, bolus=1.)
        last = ZERO + pd.Timedelta(days=10)
        f.loc[len(f)] = dict(timestamp=last, available_at=last, cbg=105.)
        train, val = temporal_split(f)
        self.assertEqual(train.timestamp.max(), ZERO)
        self.assertTrue((val.timestamp > ZERO).all())
        self.assertTrue(train.bolus.isna().all() and val.bolus.isna().all())
        s = series("Ohio2018", train, "train")
        self.assertTrue(np.isnan(s.targets(ZERO.value)[0]).all())
        self.assertGreater(series("Ohio2018", val).origins[0], ZERO.value)

    def test_visits_stay_together_in_both_slow_cohorts(self):
        for name, limit in zip(SLOW, (84962, 2090)):
            rows = [replace(recording(name), person=str(i), visit=v)
                    for i in range(limit-10, limit+1) for v in ("a", "b")]
            roles = assign(rows)
            self.assertEqual(roles, assign(list(reversed(rows))))
            for i in range(limit-10, limit+1):
                self.assertEqual(roles[name, str(i), "a"], roles[name, str(i), "b"])
            self.assertEqual(roles[name, str(limit), "a"], "test")
            self.assertEqual(list(roles.values()).count("validation"), 2)
