"""Private synthetic populations and independent analytic RMSE expectations."""
from dataclasses import asdict, replace
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

import test_outer_family as toy
import test_verified_forecasts as fixtures
from data.windows import Settings
from trainers.architecture_report import ArchitectureDesign, architecture_report
from trainers.native import timexer_plan
from trainers.native_pilot import PLAN
from trainers.outer_chronos import full_prediction_digest
from trainers.outer_family import outer_support_pin
from trainers.outer_forecasts import _participant_stats
from trainers.verified_forecasts import ForecastPopulation


END = 1_662_500
FORECAST = replace(PLAN, mode="none", optimize_alarms=False)
MATCHED = replace(PLAN, architecture="matched", mode="none")
TIMEXER = timexer_plan(PLAN)


def rebind(point, **changes):
    b = replace(point.binding, **changes)
    return replace(point, binding=b, prediction_sha256=b.digest())


def receipts(data):
    return {role: {name: p.prediction_sha256 for name, p in pop.points.items()}
            for role, pop in data.items()}


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.LockedForecastTests.setUpClass()
        base = fixtures.LockedForecastTests
        cls.original = base.data
        d = base.design
        a = replace(d.primary, update=END)
        b = replace(d.matched, update=END, best_update=END, latest_sha256="8"*64)
        cls.design = ArchitectureDesign(d.split, d.inputs, d.scaler_sha256, d.train_windows,
                                        d.validation_windows, d.test, d.holdout, PLAN, TIMEXER, a, b)

    def pair(self, d):
        result = {}
        for role, pop in self.original.items():
            a = rebind(pop.points["primary"], plan=d.reference_plan, **asdict(d.reference))
            b = rebind(pop.points["matched"], plan=d.challenger_plan, **asdict(d.challenger))
            result[role] = ForecastPopulation(pop.rows, dict(reference=a, challenger=b))
        return result

    def setUp(self):
        self.data = self.pair(self.design)
        self.kw = dict(purpose="outer_frozen", design=self.design, **self.data,
                       expected_design_sha256=self.design.digest(), prediction_pins=receipts(self.data))

    def call(self, **changes):
        return architecture_report(**(self.kw | changes))

    def reject(self, **changes):
        with patch("trainers.architecture_report.compare") as compare, self.assertRaises(ValueError):
            self.call(**changes)
        compare.assert_not_called()

    def reject_point(self, point, repin=True):
        pop = self.data["holdout"]
        changed = replace(pop, points=pop.points | {"challenger": point})
        pins = receipts(self.data | {"holdout": changed}) if repin else self.kw["prediction_pins"]
        self.reject(holdout=changed, prediction_pins=pins)

    def test_admitted_pairs_and_effective_objectives(self):
        digests = set()
        for a, b in ((PLAN, TIMEXER), (replace(PLAN, mode="cgm"), TIMEXER),
                     (FORECAST, TIMEXER), (FORECAST, MATCHED)):
            d = replace(self.design, reference_plan=a, challenger_plan=b)
            data = self.pair(d)
            digests.add(d.digest())
            with patch("trainers.paired_inference.sign_flip", side_effect=AssertionError), \
                    patch("trainers.paired_rmse.holm", side_effect=AssertionError):
                out = self.call(design=d, expected_design_sha256=d.digest(),
                                prediction_pins=receipts(data), **data)
            self.assertEqual(out["contrast"], "reference minus challenger")
            self.assertEqual(out["reference"], dict(architecture="native", mode=a.mode,
                                                    alarms=a.optimize_alarms))
            self.assertEqual(out["challenger"], dict(architecture=b.architecture, mode="none",
                                                     alarms=False))
            self.assertEqual(out["scope"], "architecture_packages" if a == FORECAST else "full_systems")
            self.assertIn("cannot isolate", out["interpretation"])
            self.assertEqual((out["updates"], out["training_seed"]), (END, 42))
            self.assertEqual((out["history_steps"], out["training_mask_probability"]), (2280, .1))
            self.assertEqual(set(out["settings"]), {"temporal", "participant", "holdout"})
            for report in out["settings"].values():
                self.assertEqual((report["seed"], report["draws"]), (42, 10000))
                for h in ("30", "60", "120", "mean"):
                    self.assertEqual(report["macro"][h]["difference"], -1.)
            text = json.dumps(out, allow_nan=False)
            for key in ("winner", "holm", "p_value", "mean_test", "family", "private-",
                        "origin_fingerprint", "sha256", d.split, d.inputs, d.test.inputs):
                self.assertNotIn(key, text)
        self.assertEqual(len(digests), 4)

    def test_analytic_visit_pooling_participant_weighting_and_horizon_columns(self):
        pop = self.data["test"]
        b = pop.points["challenger"]
        pairs = []
        for batch in DataLoader(pop.rows, batch_size=29):
            # Challenger is exact at 60 min and worse at 30 and 120.
            errors = torch.full_like(batch["future"], 100.)
            errors[:, [5, 11, 23]] = torch.tensor([2., 0., 3.])
            for i, ds in enumerate(batch["dataset"]):
                if ds.startswith("Ohio"):
                    delta = 3 if ds == "Ohio2018" else 4
                    if batch["person"][i] == "private-b":
                        delta = 7
                    errors[i, 5] = delta
            pairs.append((batch, torch.nan_to_num(batch["future"]) + errors))
        people = tuple(_participant_stats(pop.rows, pairs))
        y = torch.cat([block for _, block in pairs]).numpy()
        y.flags.writeable = False
        digest = full_prediction_digest(y, expected_inputs=b.binding.outer_inputs)
        b = rebind(replace(b, participants=people, predictions=y), array_sha256=digest)
        data = self.data | {"test": replace(pop, points=pop.points | {"challenger": b})}
        out = self.call(**data, prediction_pins=receipts(data))["settings"]
        ohio = out["temporal"]["cohorts"]["Ohio"]
        self.assertEqual(ohio["windows"], [75, 59, 35])
        self.assertEqual(ohio["people"], [2, 1, 1])
        # Ohio A contributes 36 measured origins in 2018 and 35 in 2020.
        # Ohio B contributes four at 30 min only, with equal participant weight.
        a = 1 - math.sqrt((36*3**2 + 35*4**2) / 71)
        difference = (a - 6) / 2
        self.assertAlmostEqual(ohio["30"]["difference"], difference)
        np.testing.assert_allclose(ohio["30"]["ci95"], [-6, a])
        self.assertIsNone(ohio["60"]["ci95"])
        self.assertLess(ohio["mean"]["valid_draws"], 10000)
        macro = out["temporal"]["macro"]
        self.assertAlmostEqual(macro["30"]["difference"], (difference - 2) / 3)
        self.assertEqual(macro["60"]["difference"], 1.)
        self.assertEqual(macro["120"]["difference"], -2.)
        self.assertAlmostEqual(macro["mean"]["difference"], ((difference - 2) / 3 + 1 - 2) / 3)
        self.assertAlmostEqual(out["participant"]["macro"]["mean"]["difference"], -2/3)
        self.assertEqual(out["holdout"]["macro"]["mean"]["difference"], -1.)

    def test_reject_unplanned_roles_even_if_both_plans_agree(self):
        for a, b in ((PLAN, MATCHED), (TIMEXER, FORECAST), (FORECAST, PLAN), (FORECAST, FORECAST),
                     (replace(PLAN, mode="none"), TIMEXER), (replace(PLAN, optimize_alarms=False), TIMEXER),
                     (FORECAST, replace(MATCHED, optimize_alarms=False)),
                     (replace(PLAN, ablation="context_1d"), TIMEXER),
                     (replace(FORECAST, ablation="no_metadata"), MATCHED),
                     (replace(PLAN, include_metadata=1), TIMEXER)):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                replace(self.design, reference_plan=a, challenger_plan=b).digest()
        for fields in (dict(seed=43), dict(seed=42.), dict(batch_size=16), dict(token_size=128),
                       dict(lr_interval=1250), dict(learning_rate=.01), dict(batches_per_epoch=83125)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(self.design, reference_plan=replace(FORECAST, **fields),
                        challenger_plan=replace(TIMEXER, **fields)).digest()

    def test_schedule_and_independent_pins(self):
        d = self.design
        a, b = d.reference, d.challenger
        for step in [*range(83_129, END, 83_129), END]:
            replace(d, reference=replace(a, best_update=step)).digest()
        for step in (0, 1, 83_129., END-1, END+1, 20*83_129):
            with self.assertRaises(ValueError):
                replace(d, reference=replace(a, best_update=step)).digest()
        for step in (166_258, END-1, END+1, 2*END):
            with self.assertRaises(ValueError):
                replace(d, reference=replace(a, update=step),
                        challenger=replace(b, update=step, best_update=83_129)).digest()
        for edit in (dict(challenger=a), dict(challenger=replace(b, update=END+1)),
                     dict(challenger=replace(b, validation_digest="0"*64)),
                     dict(reference=replace(a, best_sha256=b.latest_sha256)),
                     dict(reference=replace(a, latest_sha256=a.best_sha256)),
                     dict(reference=replace(a, package_sha256="A"*64)),
                     dict(train_windows=True), dict(validation_windows=0), dict(device="cuda:1"),
                     dict(test=d.holdout), dict(test=replace(d.test, inputs=d.inputs)),
                     dict(test=replace(d.test, support_sha256=d.holdout.support_sha256))):
            with self.subTest(fields=list(edit)), self.assertRaises(ValueError):
                replace(d, **edit).digest()
        # A separately pinned source package is permissible.
        alt = replace(d, challenger=replace(b, package_sha256="9"*64))
        data = self.pair(alt)
        self.reject(design=alt, **data, prediction_pins=receipts(data))
        self.call(design=alt, expected_design_sha256=alt.digest(), **data,
                  prediction_pins=receipts(data))

    def test_reject_substitution_and_reordered_rows(self):
        d = self.design
        for fields in (dict(scaler_sha256="f"*64), dict(test=replace(d.test, support_sha256="e"*64)),
                       dict(holdout=replace(d.holdout, windows=d.holdout.windows+1)),
                       dict(validation_windows=d.validation_windows+1), dict(device="cuda:0"),
                       dict(reference_plan=replace(PLAN, mode="cgm"))):
            changed = replace(d, **fields)
            self.reject(design=changed, expected_design_sha256=changed.digest())
        pins = self.kw["prediction_pins"]
        self.reject(purpose="validation_frozen")
        self.reject(expected_design_sha256="0"*64)
        self.reject(prediction_pins={"test": pins["test"]})
        self.reject(prediction_pins=pins | {"holdout": pins["test"]})
        self.reject(prediction_pins=pins | {"test": pins["test"] | {"control": "a"*64}})
        self.reject(test=self.data["holdout"], holdout=self.data["test"],
                    prediction_pins={"holdout": pins["test"], "test": pins["holdout"]})
        pop = self.data["test"]
        a, b = pop.points["reference"], pop.points["challenger"]
        for wrong in (dict(reference=b, challenger=a), dict(reference=a, challenger=a),
                      dict(reference=a), pop.points | {"matched": b}):
            data = self.data | {"test": replace(pop, points=wrong)}
            self.reject(**data, prediction_pins=receipts(data))
        with patch.object(toy, "CFG", Settings()):
            reversed_rows = toy.adapter("test", reverse=True)
        self.assertEqual(outer_support_pin(reversed_rows, partition="test"), d.test.support_sha256)
        self.reject(test=replace(pop, rows=reversed_rows))
        with patch.object(pop.rows.data, "scenario", "no_bolus", create=True):
            self.reject()

    def test_receipt_identity_even_after_repinning(self):
        b = self.data["holdout"].points["challenger"]
        for fields in (dict(settings=Settings(steps=288)), dict(settings=Settings(mask_probability=0.)),
                       dict(settings=Settings(seed=42.)), dict(plan=replace(TIMEXER, seed=42.)),
                       dict(plan=MATCHED), dict(device="cuda:0"), dict(batch_size=16),
                       dict(package_sha256="1"*64), dict(best_update=83_129), dict(update=END-1),
                       dict(validation_digest="1"*64), dict(validation_windows=99), dict(train_windows=99),
                       dict(split="e"*64), dict(inputs="e"*64), dict(outer_inputs="e"*64),
                       dict(outer_windows=99), dict(partition="test")):
            with self.subTest(fields=list(fields)):
                self.reject_point(rebind(b, **fields))

    def test_array_and_independently_recounted_errors(self):
        b = self.data["holdout"].points["challenger"]
        self.reject_point(replace(b, predictions=b.predictions.copy()))
        for y in (b.predictions[:, :-1], b.predictions.astype(np.float64)):
            y.flags.writeable = False
            self.reject_point(replace(b, predictions=y))
        y = b.predictions.copy()
        y[-1, 0] = np.nan
        y.flags.writeable = False
        self.reject_point(replace(b, predictions=y))
        self.reject_point(replace(b, participants=b.participants[1:]))
        for fields in (dict(count=999), dict(squared_error_sum=0.), dict(origin_fingerprint="a"*64)):
            self.reject_point(replace(b, participants=(replace(b.participants[0], **fields),)
                                      + b.participants[1:]))
        for column in (0, 5):
            y = b.predictions.copy()
            y[:, column] += 3
            y.flags.writeable = False
            changed = replace(b, predictions=y)
            self.reject_point(changed)
            digest = full_prediction_digest(y, expected_inputs=b.binding.outer_inputs)
            changed = rebind(changed, array_sha256=digest)
            # The unscored column is still bound by the independent receipt.
            # Re-pinning the 30 min column cannot make stale SSE valid.
            self.reject_point(changed, repin=column == 5)
