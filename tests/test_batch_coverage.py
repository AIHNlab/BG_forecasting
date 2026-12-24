"""Synthetic CPU coverage of terminal inference batches and visit-level alarms."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.windows import Series, TrainingStats, Windows
from trainers import outer_predict as predict
from trainers.frozen_linear import freeze_linear, load_linear
from trainers.native import lstm_plan, lstm_windows
from trainers.native_linear import Linear
from trainers.outer_alarms import score_outer_alarms

if __package__:
    from . import test_outer_alarms as alarms
    from . import test_outer_predict as toy
else:
    import test_outer_alarms as alarms
    import test_outer_predict as toy


def recording(n):
    # 23 warm-up slots. Isolated follow-up measurements make the final
    # origin scorable even for n=1, without creating any additional origins.
    last = 22 + n
    slots = np.r_[np.arange(last + 1), last + np.array([6, 12, 24])]
    times = pd.Timestamp("2022") + pd.to_timedelta(slots * 5, unit="min")
    frame = pd.DataFrame(dict(timestamp=times, cbg=116. + 11*np.sin(slots*.23)))
    s = Series(toy.make("Ohio2018", "test").record, "test", frame, toy.CFG)
    np.testing.assert_array_equal(s.origins, times[23:23+n].asi8)
    return s


class BatchCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = [toy.make("Ohio2018", "train")]
        cls.stats = TrainingStats(train)
        training = Windows(train, cls.stats, augment=True)
        meta = dict(cohorts={"Ohio"}, split="a"*64, inputs="b"*64, source="c"*64)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.npz"
            pin = freeze_linear(path, Linear(training), **meta)
            cls.linear = load_linear(path, expected_sha256=pin, cfg=toy.CFG,
                                     stats=cls.stats.state(), **meta)
        cls.neural = {}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            for plan in (toy.SMALL, replace(toy.SMALL, architecture="matched", mode="none"),
                         lstm_plan(toy.SMALL)):
                view = lstm_windows(training) if plan.architecture == "lstm" else training
                cls.neural[plan.architecture] = (plan, toy.frozen(view, plan))

    def evaluate(self, data, arm, size):
        view = lstm_windows(data) if arm == "lstm" else data
        rows = toy.adapter(view)
        seen = []
        ordered = predict._ordered

        def observe(source, batches):
            for batch, span in ordered(source, batches):
                seen.append(batch["origin"].numpy().copy())
                yield batch, span

        with patch.object(predict, "_ordered", observe):
            if arm in self.neural:
                plan, model = self.neural[arm]
                out = predict._predict_outer(model, rows, plan=plan, settings=view.cfg,
                                             stats=self.stats.state(), batch_size=size, retain=True)
            else:
                out = predict._predict_linear(self.linear, rows, source=arm, batch_size=size,
                                              retain=True)
        n = len(data)
        self.assertEqual([len(x) for x in seen], [min(size, n-i) for i in range(0, n, size)])
        np.testing.assert_array_equal(np.concatenate(seen), data.series[0].origins)
        self.assertEqual(out.predictions.shape, (n, 24 if arm in self.neural else 3))
        self.assertFalse(out.predictions.flags.writeable)
        self.assertTrue(np.isfinite(out.predictions).all())
        return out

    def test_same_origins_support_and_values(self):
        for n in (1, 31, 32, 33, 47, 64, 65, 96):
            s = recording(n)
            data = Windows([s], self.stats)
            # Independent exact-grid lookup, including partially observed tails.
            desired = s.origins[:, None] + np.array([30, 60, 120]) * 60_000_000_000
            target = pd.Series(s.values, index=s.times).reindex(desired.ravel())
            target = target.to_numpy(dtype="f").reshape(n, 3)
            counts = np.isfinite(target).sum(axis=0).tolist()
            self.assertTrue(np.isfinite(target[-1]).all())
            support = None
            for arm in (*self.neural, "global", "local", "persistence"):
                with self.subTest(n=n, arm=arm):
                    batched = self.evaluate(data, arm, 32)
                    single = self.evaluate(data, arm, 97)
                    np.testing.assert_allclose(batched.predictions, single.predictions,
                                               atol=1e-4, rtol=1e-6)
                    if arm == "native":
                        for direction in ("low", "high"):
                            np.testing.assert_allclose(batched.heads[direction], single.heads[direction],
                                                       atol=1e-6, rtol=1e-6)
                    for out in (batched, single):
                        report = out.report["cohorts"]["Ohio"]
                        self.assertEqual(report["people"], [1]*3)
                        self.assertEqual(report["windows"], counts)
                        points = out.predictions
                        if arm in self.neural:
                            points = points[:, [5, 11, 23]]
                        if arm == "persistence":
                            np.testing.assert_allclose(points[:, 0], s.values[23:23+n], atol=2e-5)
                        errors = np.nansum((points.astype(float) - target)**2, axis=0)
                        self.assertEqual([r.minutes for r in out.participants], [30, 60, 120])
                        self.assertEqual([r.count for r in out.participants], counts)
                        np.testing.assert_allclose([r.squared_error_sum for r in out.participants],
                                                   errors, rtol=1e-12)
                        current = [r.origin_fingerprint for r in out.participants]
                        if support is None:
                            support = current
                        self.assertEqual(current, support)

    def test_warning_crosses_inference_boundary(self):
        rows, _ = alarms.inputs()
        with torch.random.fork_rng(devices=[]):
            model = toy.frozen(rows.data, toy.SMALL)
        # Constant low-warning heads make refractory suppression and matching
        # observable across the boundary at reading 39 (origin index 16).
        for head, bias in ((model.hypoglycemia_projector, 8.), (model.forecast_projector, -4.)):
            head.projector.weight.zero_()
            head.projector.bias.fill_(bias)
        results = []
        with TemporaryDirectory() as tmp:
            pins = alarms.policy(Path(tmp), "low")
            for size in (16, len(rows)):
                out = predict._predict_outer(model, rows, plan=toy.SMALL, settings=rows.settings,
                                             stats=rows.data.stats.state(), batch_size=size, retain=True)
                arrays = dict(**alarms.MODEL, forecasts=out.predictions, **out.heads)
                results.append(score_outer_alarms(rows, **alarms.signed(rows, arrays, pins)))
        self.assertEqual(results[0], results[1])
        for visits in results[0].values():
            self.assertEqual(len(visits), 2)
            for event in visits.values():
                self.assertGreater(event.suppressed, 0)
                self.assertTrue(any(issue < 39 < onset for issue, onset in event.matches))
