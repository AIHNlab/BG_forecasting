"""Synthetic frozen receipts on both complete outer populations."""
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

import test_verified_forecasts as fixtures
from data.windows import Settings
from trainers.ablation_report import AblationDesign, _paired, ablation_report
from trainers.native import Plan
from trainers.native_pilot import PLAN
from trainers.outer_chronos import full_prediction_digest
from trainers.verified_forecasts import ForecastPopulation


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.LockedForecastTests.setUpClass()
        base = fixtures.LockedForecastTests
        d = base.design
        cls.design = AblationDesign(d.split, d.inputs, d.scaler_sha256, d.train_windows,
                                    d.validation_windows, d.test, d.holdout, PLAN,
                                    replace(PLAN, mode="cgm"), d.primary,
                                    replace(d.matched, latest_sha256="8"*64, best_update=166258))
        cls.original = base.data

    def pair(self, design):
        result = {}
        for role, pop in self.original.items():
            p = pop.points["matched"]
            binding = replace(p.binding, plan=design.control_plan, **asdict(design.control))
            control = replace(p, binding=binding, prediction_sha256=binding.digest())
            ref = pop.points["primary"]
            binding = replace(ref.binding, plan=design.reference_plan, **asdict(design.reference))
            reference = replace(ref, binding=binding, prediction_sha256=binding.digest())
            result[role] = ForecastPopulation(pop.rows, dict(reference=reference, control=control))
        return result

    def setUp(self):
        self.data = self.pair(self.design)
        self.pins = self.receipts(self.data)

    @staticmethod
    def receipts(data):
        return {role: {k: p.prediction_sha256 for k, p in pop.points.items()}
                for role, pop in data.items()}

    def call(self, **changes):
        kw = dict(purpose="outer_frozen", design=self.design,
                  expected_design_sha256=self.design.digest(), prediction_pins=self.pins, **self.data)
        return ablation_report(**(kw | changes))

    def test_descriptive_only_and_pooled_support(self):
        with patch("trainers.verified_forecasts.outer_family", side_effect=AssertionError):
            out = self.call()
        self.assertEqual(out["change"], "reconstruction_objective")
        self.assertEqual(set(out["settings"]), {"participant", "temporal", "holdout"})
        for report in out["settings"].values():
            for h in ("30", "60", "120", "mean"):
                self.assertAlmostEqual(report["macro"][h]["difference"], -1.)
        ohio = out["settings"]["temporal"]["cohorts"]["Ohio"]
        self.assertEqual(ohio["people"], [2, 1, 1])
        self.assertEqual(ohio["30"]["ci95"], [-1., -1.])
        self.assertIsNone(ohio["60"]["ci95"])
        self.assertGreater(ohio["windows"][0], 64)
        text = json.dumps(out, allow_nan=False)
        for k in ("winner", "holm", "p_value", "family", "private-", self.design.inputs):
            self.assertNotIn(k, text)

    def test_training_changes(self):
        for fields, change in ((dict(optimize_alarms=False), "alarm_objective"),
                               (dict(ablation="no_diagnosis_treatment"), "no_diagnosis_treatment"),
                               (dict(ablation="context_1d"), "context_1d")):
            d = replace(self.design, control_plan=replace(PLAN, **fields))
            data = self.pair(d)
            out = self.call(design=d, expected_design_sha256=d.digest(),
                            prediction_pins=self.receipts(data), **data)
            self.assertEqual(out["change"], change)

    def test_joint_auxiliary_objectives(self):
        single = self.call()
        self.assertNotIn("interpretation", single)
        for mode, seed in (("full", 42), ("cgm", 44)):
            a = replace(PLAN, mode=mode, seed=seed)
            b = replace(a, mode="none", optimize_alarms=False)
            d = replace(self.design, reference_plan=a, control_plan=b)
            data = self.pair(d)
            out = self.call(design=d, expected_design_sha256=d.digest(),
                            prediction_pins=self.receipts(data), **data)
            self.assertEqual(out["change"], "joint_auxiliary_objectives")
            self.assertEqual(out["training_seed"], seed)
            self.assertEqual(out["reference"], dict(mode=mode, alarms=True, ablation="none"))
            self.assertEqual(out["control"], dict(mode="none", alarms=False, ablation="none"))
            self.assertIn("cannot identify", out["interpretation"])
            self.assertIn("either loss separately", out["interpretation"])
            self.assertEqual(out["settings"], single["settings"])
            for field in ("holm", "p_value", "winner", "architecture"):
                self.assertNotIn(field, json.dumps(out))
            pop = data["test"]
            data["test"] = replace(pop, points=dict(reference=pop.points["control"],
                                                    control=pop.points["reference"]))
            with self.assertRaises(ValueError):
                self.call(design=d, expected_design_sha256=d.digest(),
                          prediction_pins=self.receipts(data), **data)

    def test_only_two_directional_joint_recipes(self):
        modes = ("full", "cgm", "none")
        for first in modes:
            for second in modes:
                if first == second:
                    continue
                for alarms in (False, True):
                    a = replace(PLAN, mode=first, optimize_alarms=alarms)
                    b = replace(PLAN, mode=second, optimize_alarms=not alarms)
                    d = replace(self.design, reference_plan=a, control_plan=b)
                    if first in ("full", "cgm") and second == "none" and alarms:
                        d.digest()
                    else:
                        with self.assertRaises(ValueError):
                            d.digest()

    def test_joint_extra_changes_and_unequal_budget(self):
        b = replace(PLAN, mode="none", optimize_alarms=False)
        d = replace(self.design, control_plan=b)
        for edit in (replace(d, control=replace(d.control, update=d.control.update + 1)),
                     replace(d, control_plan=replace(b, seed=43)),
                     replace(d, control_plan=replace(b, lr_interval=1250)),
                     replace(d, control_plan=replace(b, ablation="context_1d")),
                     replace(d, reference_plan=replace(PLAN, ablation="no_metadata")),
                     replace(d, reference_plan=replace(PLAN, ablation="no_missing_token"),
                             control_plan=replace(b, ablation="no_missing_token"))):
            with self.assertRaises(ValueError):
                edit.digest()

    def test_reject_drift_and_duplicate_checkpoints(self):
        d = self.design
        for fields in (dict(control=d.reference),
                       dict(control=replace(d.control, best_sha256=d.reference.best_sha256)),
                       dict(control=replace(d.control, update=200000)),
                       dict(control=replace(d.control, validation_digest="c"*64)),
                       dict(control_plan=PLAN),
                       dict(control_plan=replace(PLAN, mode="none", architecture="matched")),
                       dict(control_plan=replace(d.control_plan, seed=43)),
                       dict(control_plan=replace(d.control_plan, learning_rate=.01)),
                       dict(control_plan=replace(d.control_plan, optimize_alarms=False)),
                       dict(control_plan=replace(d.control_plan, ablation="no_metadata"))):
            with self.subTest(fields=list(fields)), self.assertRaises(ValueError):
                replace(d, **fields).digest()

    @staticmethod
    def plan_aliases(plan):
        class Mode(str):
            pass

        class LoosePlan(Plan):
            def __eq__(self, other):
                return True

        return (replace(plan, include_metadata=1), replace(plan, channel_tokens=1),
                replace(plan, seed=42.0), replace(plan, sigma=2),
                replace(plan, mode=Mode(plan.mode)), LoosePlan(**asdict(plan)))

    def test_design_requires_exact_plan_fields_in_both_arms(self):
        for key in ("reference_plan", "control_plan"):
            for alias in self.plan_aliases(getattr(self.design, key)):
                with self.subTest(key=key, alias=alias), self.assertRaises(ValueError):
                    replace(self.design, **{key: alias}).digest()

    def test_repinning_cannot_change_plan_or_settings_types(self):
        class LooseSettings(Settings):
            def __eq__(self, other):
                return True

        pop = self.data["test"]
        for name, point in pop.points.items():
            edits = [dict(plan=p) for p in self.plan_aliases(point.binding.plan)]
            edits.extend(dict(settings=s) for s in
                         (Settings(stride=True), Settings(seed=42.0), LooseSettings()))
            for edit in edits:
                binding = replace(point.binding, **edit)
                repinned = replace(point, binding=binding, prediction_sha256=binding.digest())
                changed = replace(pop, points=pop.points | {name: repinned})
                pins = self.receipts(self.data | {"test": changed})
                with self.subTest(name=name, edit=edit), self.assertRaises(ValueError):
                    self.call(test=changed, prediction_pins=pins)

    def test_row_settings_require_exact_types(self):
        rows = self.data["test"].rows
        for obj, key in ((rows, "settings"), (rows.data, "cfg"), (rows.data.series[0], "cfg")):
            with self.subTest(source=type(obj)), patch.object(obj, key, Settings(stride=True)):
                with self.assertRaises(ValueError):
                    self.call()

    def test_recount_accepts_independently_specified_point_plans(self):
        design = replace(self.design, reference_plan=replace(PLAN, mode="none", optimize_alarms=False),
                         control_plan=replace(PLAN, mode="none", architecture="matched"))
        data = self.pair(design)
        ref, ctl = _paired("test", data["test"], design, self.receipts(data)["test"])
        self.assertEqual(tuple(ref), data["test"].points["reference"].participants)
        self.assertEqual(tuple(ctl), data["test"].points["control"].participants)

    def test_changed_scaler_support_and_frozen_design(self):
        d = self.design
        for edit in (replace(d, scaler_sha256="f"*64),
                     replace(d, test=replace(d.test, support_sha256="e"*64)),
                     replace(d, control_plan=replace(PLAN, ablation="no_metadata"))):
            with self.assertRaises(ValueError):
                self.call(design=edit, expected_design_sha256=edit.digest())
        with self.assertRaises(ValueError):
            self.call(expected_design_sha256="f"*64)

    def test_swaps_even_with_reassigned_receipts(self):
        p = self.data["test"]
        a, b = p.points["reference"], p.points["control"]
        for x, y in ((b, a), (a, a), (b, b), (a, self.original["test"].points["matched"])):
            pop = replace(p, points=dict(reference=x, control=y))
            with self.assertRaises(ValueError):
                self.call(test=pop, prediction_pins=self.receipts(self.data | {"test": pop}))
        for kw in (dict(test=self.data["holdout"]), dict(purpose="validation_frozen"),
                   dict(expected_design_sha256="0"*64),
                   dict(prediction_pins=self.pins | {"holdout": self.pins["test"]})):
            with self.assertRaises(ValueError):
                self.call(**kw)

    def test_recount_and_binding(self):
        p = self.data["holdout"]
        ctl = p.points["control"]
        def reject(x, repin=False):
            changed = replace(p, points=p.points | {"control": x})
            pins = self.receipts(self.data | {"holdout": changed}) if repin else self.pins
            with self.assertRaises(ValueError):
                self.call(holdout=changed, prediction_pins=pins)

        reject(replace(ctl, participants=ctl.participants[:-1]))
        for fields in (dict(count=999), dict(origin_fingerprint="f"*64), dict(squared_error_sum=0.)):
            reject(replace(ctl, participants=(replace(ctl.participants[0], **fields),)
                           + ctl.participants[1:]))
        reject(replace(ctl, predictions=ctl.predictions.copy()))
        y = ctl.predictions.copy()
        y[0, 0] += 1
        y.flags.writeable = False
        reject(replace(ctl, predictions=y))
        # Even a separately valid array receipt cannot authenticate stale SSE.
        y = ctl.predictions.copy()
        y[:, [5, 11, 23]] += 1
        y.flags.writeable = False
        digest = full_prediction_digest(y, expected_inputs=ctl.binding.outer_inputs)
        binding = replace(ctl.binding, array_sha256=digest)
        reject(replace(ctl, predictions=y, binding=binding, prediction_sha256=binding.digest()),
               repin=True)
        for fields in (dict(package_sha256="d"*64), dict(device="cuda:0"), dict(batch_size=16),
                       dict(settings=replace(ctl.binding.settings, mask_probability=0.)),
                       dict(outer_inputs="a"*64), dict(split="e"*64)):
            binding = replace(ctl.binding, **fields)
            reject(replace(ctl, binding=binding, prediction_sha256=binding.digest()), repin=True)
        with patch.object(p.rows.data, "scenario", "no_bolus", create=True):
            reject(ctl)
