"""Synthetic private pairing and exclusion checks, without grid scoring."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import HORIZONS, STEP, Series, Settings, TrainingStats, Windows
from trainers.grid_pairs import iter_grid_pairs


def series(name="T1DEXI", role="validation", visit="v", day=0, n=83, edit=None):
    r = Recording(name, "p", visit, Path(), Clinical(name))
    t = pd.date_range(pd.Timestamp("2022-01-01")+pd.Timedelta(days=day),
                      periods=n, freq=f"{r.cadence}min")
    frame = pd.DataFrame(dict(timestamp=t, cbg=90. + np.arange(n)))
    if edit:
        edit(frame)
    return Series(r, role, frame, Settings(steps=48))


def windows(*visits):
    return Windows(visits, TrainingStats.from_state(dict(mean=[100., 0., 0.], scale=[1.]*3,
                                                         count=[1, 0, 0], tokens=[])))


def forecasts(data):
    a = np.full((len(data), 24), np.nan)
    a[:, [5, 11, 23]] = np.arange(len(data)*3).reshape(-1, 3) + 100.
    return a


def direct(s, h, points):
    actual, forecast = [], []
    measured = 0
    for k, origin in enumerate(s.origins):
        y, offsets = s.targets(origin)
        if not np.isfinite(y[h-1]):
            previous = None
            continue
        measured += 1
        stamp = origin + h*STEP + round(offsets[h-1]*1e9)
        current = (origin, stamp, y[h-1], points[k])
        if k and previous is not None and all(
                s.times.searchsorted(b) == s.times.searchsorted(a)+1
                and abs(b-a-s.cadence*STEP) <= 120*10**9
                for a, b in zip(previous[:2], current[:2])):
            actual.append([previous[2], current[2]])
            forecast.append([previous[3], current[3]])
        previous = current
    return measured, np.asarray(actual).reshape(-1, 2), np.asarray(forecast).reshape(-1, 2)


class GridTests(unittest.TestCase):
    def check(self, data):
        pred = forecasts(data)
        base = 0
        for s in data.series:
            for h in HORIZONS:
                expected = direct(s, h, pred[base:base+len(s.origins), h-1])
                for chunk, matrix in ((1, pred), (7, pred[:, [5, 11, 23]]), (8192, pred)):
                    group = [g for g in iter_grid_pairs(data, matrix, chunk=chunk)
                             if g.visit_key == s.record.key and g.horizon_minutes == h*5]
                    self.assertEqual(sum(g.origins for g in group), len(s.origins))
                    self.assertEqual(sum(g.measured_points for g in group), expected[0])
                    for g in group:
                        self.assertEqual(g.cadence_minutes, s.record.cadence)
                        self.assertEqual(g.cohort, s.cohort)
                        self.assertEqual(g.measured_points, g.pairs + g.no_predecessor
                                         + g.origin_gap + g.reference_gap)
                        self.assertFalse(g.actual.flags.writeable or g.forecast.flags.writeable)
                    np.testing.assert_equal(np.concatenate([g.actual for g in group]), expected[1])
                    np.testing.assert_equal(np.concatenate([g.forecast for g in group]), expected[2])
            base += len(s.origins)

    def test_all_roles_native_slots_and_visit_boundaries(self):
        self.check(windows(series(day=2), series(visit="second")))
        self.check(windows(series("AI4Food", "test")))
        self.check(windows(series("Shanghai_T1DM", "holdout")))

    def test_isolated_and_absent_targets_still_count(self):
        data = windows(series(n=30))
        blocks = list(iter_grid_pairs(data, forecasts(data)))
        self.assertEqual([g.measured_points for g in blocks], [1, 0, 0])
        self.assertEqual([g.no_predecessor for g in blocks], [1, 0, 0])
        self.assertTrue(all(g.actual.shape == g.forecast.shape == (0, 2) for g in blocks))

    def test_jitter_ties_skipped_and_outage(self):
        def edit(f):
            # Both endpoints are measured but spacing exceeds cadence +120s.
            f.loc[29, "timestamp"] -= pd.Timedelta(seconds=120)
            f.loc[30, "timestamp"] += pd.Timedelta(seconds=120)
            # Extra measurement between two exact targets prevents adjacency.
            f.loc[90] = [f.loc[38, "timestamp"] + pd.Timedelta(seconds=150), 300.]
            f.loc[45, "timestamp"] -= pd.Timedelta(seconds=120)
            f.loc[91] = [f.loc[45, "timestamp"] + pd.Timedelta(seconds=240), 400.]
            f.loc[55, "cbg"] = np.nan
        for name in ("T1DEXI", "AI4Food"):
            data = windows(series(name, n=88, edit=edit))
            self.check(data)
            groups = list(iter_grid_pairs(data, forecasts(data), chunk=3))
            self.assertGreater(sum(g.reference_gap for g in groups), 0)
            self.assertGreater(sum(g.origin_gap for g in groups), 0)

    def test_inclusive_reference_spacing_boundary(self):
        for ns in (0, 1):
            def edit(f):
                f.loc[29, "timestamp"] -= pd.Timedelta(seconds=60)
                f.loc[30, "timestamp"] += pd.Timedelta(seconds=60, nanoseconds=ns)
            data = windows(series(edit=edit))
            first = next(iter_grid_pairs(data, forecasts(data), chunk=2))
            self.assertEqual(first.measured_points, 2)
            self.assertEqual(first.pairs, 1-ns)
            self.assertEqual(first.reference_gap, ns)
            if first.pairs:
                np.testing.assert_equal(first.actual, [[119., 120.]])

    def test_shape_finite_and_chunk(self):
        data = windows(series())
        a = forecasts(data)
        for bad in (a[:-1], a[:, :4], a.astype(complex), a.astype(bool), a.tolist()):
            with self.assertRaises(ValueError):
                next(iter_grid_pairs(data, bad))
        for col in (5, 11, 23):
            bad = a.copy()
            bad[-1, col] = np.inf
            with self.assertRaises(ValueError):
                next(iter_grid_pairs(data, bad, chunk=1))
        for chunk in (0, True, -1, 1.5):
            with self.assertRaises(ValueError):
                next(iter_grid_pairs(data, a, chunk=chunk))

    def test_sparse_tail_does_not_remove_earlier_pairs(self):
        def sparse(frame):
            frame.loc[80:, "timestamp"] += pd.to_timedelta(np.arange(len(frame)-80)*15, unit="min")
        data = windows(series(n=200, edit=sparse))
        batches = list(iter_grid_pairs(data, forecasts(data)))
        self.assertTrue(all(b.pairs > 0 for b in batches))

    def test_invalid_visits_roles_and_markers(self):
        base = windows(series())
        for data in (windows(series(), series(day=2)), windows(series(), series(visit="overlap")),
                     windows(series("Ohio2018"), series("Ohio2020")), windows(series(role="train")),
                     windows(series("Ohio2018", visit="testing")),
                     windows(series("Tidepool_SAP100", visit="test")),
                     windows(series("Shanghai_T1DM")), windows(series("unknown"))):
            with self.assertRaises(ValueError):
                next(iter_grid_pairs(data, forecasts(data)))
        for field, value in (("augment", True), ("withhold", [1]), ("scenario", "no_events"),
                             ("_chronos_split", "pin")):
            data = deepcopy(base)
            setattr(data, field, value)
            with self.assertRaises(ValueError):
                next(iter_grid_pairs(data, forecasts(data)))
        for field, value in (("cadence", 3), ("_chronos_sample", True), ("partition", "test"),
                             ("times", base.series[0].times[::-1]),
                             ("origins", base.series[0].origins[::2])):
            data = deepcopy(base)
            setattr(data.series[0], field, value)
            data.ends[0] = len(data.series[0].origins)
            with self.assertRaises(ValueError):
                next(iter_grid_pairs(data, forecasts(data)))
        data = deepcopy(base)
        data.cfg = data.series[0].cfg = replace(data.cfg, stride=2)
        with self.assertRaises(ValueError):
            next(iter_grid_pairs(data, forecasts(data)))
