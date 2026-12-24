"""Generated rows and synthetic frozen arrays only."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers import alarm_policy as policy
from trainers.dubosson_batches import FrozenRun, audit_batches
from trainers.frozen_outer_points import _bind_points
from trainers.native_pilot import PLAN
from trainers.native_run import input_digest
from trainers.outer_alarms import alarm_prediction_digest
from trainers.outer_forecasts import _OuterRows
from trainers.outer_predict import _Output
from trainers.validation_threshold import _aggregate, _DAY_NS
from trainers.verified_validation import _scaler


NAME = "Glucobench_Dubosson"
MODEL = dict(package_sha256="a"*64, best_sha256="b"*64, validation_digest="c"*64,
             split="d"*64, best_update=83129)


def artifact(root, direction):
    # Fabricated evidence with an inclusive low cutoff and disabled high policy.
    binding = policy.PolicyBinding(*MODEL.values(), direction, .5)
    active = direction == "low"

    def row(t):
        hit = int(active and t <= .5)
        return _aggregate({(c, 0): (int(active), hit, 0, _DAY_NS)
                           for c in policy._PRIMARY}, t, .5)

    grid = [row(t) for t in policy._GRID]
    evidence = dict(direction=direction, false_alerts_per_day=.5, disabled=not active,
                    reason=None if active else "no_events", candidates=grid,
                    selected=grid[50] if active else dict(grid[-1], threshold=None))
    raw = policy._canonical(dict(schema=policy._SCHEMA, binding=asdict(binding), evidence=evidence))
    path = root / direction
    path.write_bytes(raw)
    path.chmod(0o600)
    return path, sha256(raw).hexdigest()


def visit(i, n=8, name=NAME):
    record = Recording(name, f"synthetic-{i}", "source", Path(), Clinical(name))
    t = pd.date_range("2024", periods=n+120//record.cadence-1, freq=f"{record.cadence}min")
    return Series(record, "holdout", pd.DataFrame(dict(timestamp=t, cbg=100.+i)), Settings())


def frozen(series, *, change=False, size=8, model=MODEL, **overrides):
    stats = TrainingStats.from_state(dict(mean=[110., 2., 10.], scale=[10., 1., 2.],
                                          count=[120, 6, 4], tokens=["type1"]))
    data = Windows(series, stats)
    rows = _OuterRows(data, partition="holdout", settings=data.cfg,
                      expected_cohorts={s.cohort for s in series},
                      expected_visits=[s.record.key for s in series])
    inputs = input_digest(data)
    y = np.empty((len(rows),24), np.float32)
    heads = dict(low=np.zeros(len(rows)), high=np.zeros(len(rows)))
    k = 0
    for s in series:
        n = len(s.origins)
        y[k:k+n] = s.values[0] + np.arange(n)[:,None]
        if s.cohort == NAME and s.values[0] == 100:
            y[k,3:6] = [69, 69, 70]
            heads["low"][k:k+2] = [np.nextafter(.5, 0.), .5]
            if change:
                heads["low"][k] = .5
                heads["high"][k] = 1.
                y[k,5] = np.nextafter(np.float32(70), np.float32(0))
                y[k,11:14] = 181.
                y[k,23] += 1.
        k += n
    for a in (y, *heads.values()):
        a.flags.writeable = False
    args = dict(model, plan=PLAN, settings=data.cfg, partition="holdout", latest_sha256="e"*64,
                inputs="f"*64, train_windows=200, validation_windows=120, update=166258,
                outer_inputs=inputs, batch_size=size, device="cpu")
    points = _bind_points(_Output({"alarm_bce": None}, [], y, heads), len(rows),
                          **(args | overrides))
    b = points.binding
    alarm = alarm_prediction_digest(rows, forecasts=y, **heads, package_sha256=b.package_sha256,
                                    checkpoint_sha256=b.best_sha256, selected_update=b.best_update,
                                    split_digest=b.split, validation_input_digest=b.validation_digest)
    return FrozenRun(rows, points, heads, inputs, points.prediction_sha256, alarm)


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.mixed = [visit(9, 5, "Glucobench_Broll"), visit(10, 4, "Shanghai_T1DM")]
        self.mixed.extend(visit(i) for i in range(7))
        self.nine = [visit(7, 3), *(visit(i) for i in reversed(range(7))), visit(8, 3)]
        self.left = frozen(self.mixed)
        self.right = frozen(self.nine)
        self.kw = dict(plan=PLAN, scaler_sha256=_scaler(self.left.rows.data.stats), budget=.5,
                       policies={d: artifact(Path(temp.name), d) for d in ("low", "high")})

    def test_mixed_order_and_tails(self):
        result = audit_batches(self.left, self.right, **self.kw)
        self.assertEqual(result["origins"], 56)
        self.assertEqual(result["points_mgdl"]["all"]["count"], 56*24)
        self.assertEqual(result["points_mgdl"]["all"]["changed"], 0)
        self.assertEqual(result["batch"], dict(size=8, primary_tail_size=1, nine_tail_size=6,
                         primary_tail_overlap=1, nine_tail_overlap=3, both_tails=0,
                         changed_tail_membership=4, changed_position=56))
        self.assertNotIn("synthetic-", json.dumps(result, allow_nan=False))
        exact = audit_batches(frozen(self.mixed, size=1), frozen(self.nine, size=1), **self.kw)
        self.assertFalse(any(v for k,v in exact["batch"].items() if k != "size"))

    def test_exact_changes_and_refractory(self):
        out = audit_batches(self.left, frozen(self.nine, change=True), **self.kw)
        points = out["points_mgdl"]
        self.assertEqual(points["all"]["changed"], 5)
        self.assertEqual(points["30"]["max_abs"], float(np.spacing(np.float32(70))))
        self.assertEqual(points["60"]["max_abs"], 81.)
        self.assertEqual(points["120"]["max_abs"], 1.)
        self.assertEqual(out["scores"]["low"]["max_abs"], .5-np.nextafter(.5, 0.))
        self.assertEqual(out["scores"]["high"]["max_abs"], 1.)
        choices = out["decision_changes"]
        self.assertEqual(choices["low"]["head"], dict(flags=1, at_risk=1, issued=2))
        self.assertEqual(choices["low"]["forecast"]["issued"], 1)
        self.assertEqual(choices["high"]["head"]["issued"], 0)
        self.assertEqual(choices["high"]["forecast"]["flags"], 0)
        self.assertEqual(choices["high"]["forecast_with_confirmation"]["issued"], 1)

    def test_identity_and_population(self):
        for bad in (replace(self.right, expected_inputs="0"*64),
                    replace(self.right, expected_point_sha256="0"*64),
                    replace(self.right, expected_alarm_sha256="0"*64),
                    replace(self.right, heads=dict(self.right.heads, low=self.right.heads["high"])),
                    frozen(self.nine, plan=replace(PLAN, mode="cgm")),
                    frozen(self.nine, best_sha256="0"*64), frozen(self.nine, size=4),
                    frozen(self.nine, device="cuda:0"), frozen(self.nine[:-1]),
                    frozen(self.nine[:2]+[visit(20)]+self.nine[3:])):
            with self.assertRaises(ValueError):
                audit_batches(self.left, bad, **self.kw)
        with self.assertRaises(ValueError):
            audit_batches(frozen(self.mixed[2:]), self.right, **self.kw)
        for change in (dict(scaler_sha256="0"*64), dict(budget=1.),
                       dict(policies=dict.fromkeys(("low","high"), self.kw["policies"]["low"]))):
            with self.assertRaises(ValueError):
                audit_batches(self.left, self.right, **(self.kw | change))

    def test_repinned_visit_changes(self):
        s = self.nine[1]
        s.values[0] += 1.
        with self.assertRaises(ValueError):
            audit_batches(self.left, frozen(self.nine), **self.kw)
        s.values[0] -= 1.
        s.record = replace(s.record, clinical=replace(s.record.clinical, age=33.))
        with self.assertRaises(ValueError):
            audit_batches(self.left, frozen(self.nine), **self.kw)
        self.nine[1] = visit(6, 9)
        with self.assertRaises(ValueError):
            audit_batches(self.left, frozen(self.nine), **self.kw)

    def test_current_low_and_batch_32(self):
        for s in (self.mixed[2], self.nine[-2]):
            s.values[s.times.searchsorted(s.origins[0])] = 60.
        out = audit_batches(frozen(self.mixed, size=32), frozen(self.nine, change=True, size=32),
                            **self.kw)
        self.assertEqual(out["batch"]["primary_tail_overlap"], 1)
        self.assertEqual(out["batch"]["nine_tail_overlap"], 27)
        for source in ("head", "forecast", "forecast_with_confirmation"):
            self.assertEqual(out["decision_changes"]["low"][source],
                             dict(flags=1, at_risk=0, issued=0))

    def test_changed_arrays_and_padding(self):
        x = self.right.points.predictions.copy()
        x[-1,-1] += 1.
        x.flags.writeable = False
        changed = replace(self.right, points=replace(self.right.points, predictions=x))
        with self.assertRaises(ValueError):
            audit_batches(self.left, changed, **self.kw)
        self.right.heads["high"].flags.writeable = True
        with self.assertRaises(ValueError):
            audit_batches(self.left, self.right, **self.kw)
        self.right.heads["high"].flags.writeable = False
        self.nine[1].start[0] -= 1
        with self.assertRaises(ValueError):
            audit_batches(self.left, self.right, **self.kw)
