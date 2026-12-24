"""Synthetic CPU checks. No study data or optimizer steps."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.partitions import HOLDOUT
from data.windows import STEP, Series, Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from pipeline.outer_manifest import _boundaries, outer_manifest
from pipeline.recent_coverage import recent_coverage, verify_recent_coverage
from test_frozen_outer_points import SMALL, pin
from test_outer_manifest import synthetic
from test_recent_coverage import FIVE, FIFTEEN, history
from trainers import recent_reporting as rr
from trainers.native import build
from trainers.native_pilot import PLAN
from trainers.native_run import Selection, input_digest
from trainers.verified_forecasts import SelectionPin
from trainers.verified_validation import _scaler, read_verified_validation


def checkpoint(root, verified, plan, shared):
    """Synthetic closed cycle. All checks tie at the first epoch's minimum."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        weights = build(verified.validation, plan).state_dict()
    cfg = dict(shared, plan=asdict(plan), objective=plan.objective, settings=asdict(Settings()),
               stats=verified.validation.stats.state(), package_sha256="a"*64)
    selection, reports = Selection(), []
    for step in (*range(plan.batches_per_epoch, plan.cycle_updates, plan.batches_per_epoch),
                 plan.cycle_updates):
        end = step == plan.cycle_updates
        counts = {c: dict(windows=[3]*3, people=[1]*3, rmse=[1.]*3, mae=[1.]*3)
                  for c in sorted(DEVELOPMENT)}
        reports.append(dict(update=step, cycle_end=end, score=1., rmse=[1.]*3,
                            alarm_bce=[1., 1.], cohorts=counts))
        selection.observe(1., step, cycle_end=end, patience=plan.patience, min_delta=plan.min_delta)
    best = dict(cfg, update=selection.best_update, draws=selection.best_update*plan.batch_size,
                epoch=0, report=reports[0], model=weights)
    state = dict(config=cfg, status="paused", update=step, draws=step*plan.batch_size, model=weights,
                 history=reports, selection=asdict(selection), best=best, performance=[dict(update=step)])
    torch.save(state, root/"latest.pt")
    torch.save(best, root/"best.pt")
    return SelectionPin(cfg["package_sha256"], pin(root/"latest.pt"), pin(root/"best.pt"),
                        verified.validation_digest, step, selection.best_update)


def visit(blocks, name, offsets, level, *, role="holdout", visit="short"):
    group = blocks[role]
    i = next(i for i, s in enumerate(group) if s.record.dataset == name
             and (role == "test" or s.record.visit == visit))
    old = group[i]
    frame = pd.DataFrame(dict(timestamp=pd.to_datetime(old.times[0] + offsets, utc=True),
                              cbg=level, bolus=1., carbInput=10.))
    group[i] = Series(old.record, role, frame, Settings())
    return group[i]


def zero(model, inputs):
    return None, torch.zeros(len(inputs["x"]), 24), None, None


class RecentReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = synthetic()
        a = next(s for s in cls.base["holdout"] if s.cohort == FIVE and s.record.visit == "v")
        extra = deepcopy(a)
        extra.record = replace(a.record, visit="second")
        cls.base["holdout"].append(extra)
        visit(cls.base, FIVE, (288 + np.arange(56))*STEP, 115., visit="second")
        cls.split = _boundaries([s for group in cls.base.values() for s in group], {})
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        path = cls.root/"fixture.npz"
        write_pack({k: cls.base[k] for k in ("train", "validation")}, cls.split, path)
        data = datasets(read_pack(path, cls.split))
        train, val = data["train"], data["validation"]
        cls.shared = dict(split=cls.split, inputs=input_digest(train, val), train_windows=len(train),
                          validation_windows=len(val))
        cls.scaler = _scaler(train.stats)
        cls.verified = read_verified_validation(path, archive_sha256=pin(path),
                                                scaler_sha256=cls.scaler, plan=PLAN, **cls.shared)
        cls.selection = checkpoint(cls.root, cls.verified, SMALL, cls.shared)

    def setUp(self):
        self.blocks = deepcopy(self.base)
        self.pins = dict(split=self.split, expected_split=self.split, scaler_sha256=self.scaler,
                         frozen=self.verified.validation.stats.state())
        # Keep the production cycle, batch size, masking and schedule. Only
        # shrink encoder dimensions for repeated negative cases.
        plan = patch.object(rr, "PLAN", SMALL)
        plan.start()
        self.addCleanup(plan.stop)

    def freeze(self, role="holdout", plan=SMALL, selection=None):
        self.pins["expected_content_sha256"] = outer_manifest(
            self.blocks, split=self.split).content_sha256
        self.coverage = {r: recent_coverage(self.blocks, role=r, **self.pins)
                         for r in ("test", "holdout")}
        self.rows = verify_recent_coverage(self.blocks, role=role, **self.pins,
                                           expected_coverage_sha256=self.coverage[role].coverage_sha256)
        d = rr.RecentDesign(plan, selection or self.selection, **self.shared,
                            content_sha256=self.pins["expected_content_sha256"],
                            scaler_sha256=self.scaler, device="cpu",
                            test_coverage_sha256=self.coverage["test"].coverage_sha256,
                            holdout_coverage_sha256=self.coverage["holdout"].coverage_sha256)
        self.kw = dict(role=role, purpose="recent_frozen", split=self.split, design=d,
                       expected_design_sha256=d.digest())
        return d

    def predict(self, **changes):
        return rr.predict_recent(self.root, self.verified, self.blocks, **(self.kw | changes))

    def report(self, points, receipt, **changes):
        return rr.recent_report(points, self.verified, self.blocks, expected_prediction_sha256=receipt,
                                **(self.kw | changes))

    def test_canonical_cgm_no_future_dependence_or_alarm_scoring(self):
        plan = replace(PLAN, mode="cgm")
        with TemporaryDirectory() as tmp, patch.object(rr, "PLAN", PLAN):
            self.root = Path(tmp)
            selected = checkpoint(self.root, self.verified, plan, self.shared)
            forecasts, receipts = [], []
            s = visit(self.blocks, FIVE, np.r_[history(1, 18), 48*STEP], 115.)
            for y in (90., 190.):
                s.values[-1] = y
                self.freeze(plan=plan, selection=selected)
                with patch.object(rr, "forward", wraps=rr.forward) as run, \
                        patch.object(torch.Tensor, "sigmoid", side_effect=AssertionError), \
                        patch("data.windows.TrainingStats.__init__", side_effect=AssertionError):
                    points = self.predict()
                    receipt = points.prediction_sha256
                    report = self.report(points, receipt)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(set(run.call_args.args[1]), {"x", "metadata"})
                self.assertEqual(points.predictions.shape, (1, 24))
                self.assertFalse(points.predictions.flags.writeable)
                forecasts.append(points.predictions)
                receipts.append(receipt)
                h = report["cohorts"][FIVE]["horizons"]
                self.assertEqual(h["30"], dict(supported=False, people=0, visits=0, targets=0, rmse=None))
                self.assertEqual(h["60"], h["30"])
                self.assertEqual(h["120"]["rmse"], abs(float(points.predictions[0, 23]) - y))
            np.testing.assert_array_equal(*forecasts)
            self.assertNotEqual(*receipts)

    def test_distinct_people_visits_tail_cadence_and_target_support(self):
        for name, hole, day, value in (("v", 17, 0, 115.), ("second", 3, 1, 195.), ("short", 10, 0, 130.)):
            visit(self.blocks, FIVE, (np.delete(np.arange(76), hole) + day*288)*STEP, value, visit=name)
        visit(self.blocks, FIFTEEN, np.delete(np.arange(30), 2)*3*STEP, 135., visit="v")
        visit(self.blocks, FIFTEEN, history(3, 6), 110.)
        self.freeze()
        expected = iter(DataLoader(self.rows, batch_size=32))

        def check(model, inputs):
            batch = next(expected)
            self.assertFalse(torch.is_grad_enabled() or model.training)
            self.assertEqual(set(inputs), {"x", "metadata"})
            torch.testing.assert_close(inputs["x"], batch["x"], rtol=0, atol=0)
            for k, v in inputs["metadata"].items():
                if torch.is_tensor(v):
                    torch.testing.assert_close(v, batch["metadata"][k], rtol=0, atol=0)
                else:
                    self.assertEqual(v, batch["metadata"][k])
            return zero(model, inputs)

        with patch.object(rr, "forward", side_effect=check) as run:
            points = self.predict()
            receipt = points.prediction_sha256
            report = self.report(points, receipt)
        self.assertEqual([len(c.args[1]["x"]) for c in run.call_args_list], [32, 1])
        self.assertEqual(report["origins"], 33)
        self.assertEqual(set(report["cohorts"]), HOLDOUT)
        self.assertEqual(report["units"], "mg/dL")
        mu = float(np.float32(self.rows.stats.mean[0]))
        err = (math.sqrt((17*(mu-115)**2 + 3*(mu-195)**2)/20) + abs(mu-130)) / 2
        for name, item in report["cohorts"].items():
            ref = self.coverage["holdout"].coverage[name]
            self.assertEqual(item["eligible"], ref["incomplete"])
            self.assertEqual(item["cadence_minutes"], ref["cadence_minutes"])
            for h, row in item["horizons"].items():
                counts = ref["targets_" + h]
                self.assertEqual((row["people"], row["visits"], row["targets"]),
                                 (counts["people"], counts["visits"], counts["origins"]))
                if name == FIVE:
                    self.assertEqual(row, dict(supported=True, people=2, visits=3, targets=30, rmse=err))
                elif name == FIFTEEN:
                    self.assertEqual(row, dict(supported=True, people=1, visits=1,
                                               targets=2, rmse=abs(mu-135)))
                else:
                    self.assertFalse(row["supported"])
                    self.assertIsNone(row["rmse"])
        public = json.dumps(report, allow_nan=False)
        for private in (self.split, receipt, "second", "short", "predictions", "alarm", "person"):
            self.assertNotIn(private, public)

    def test_native_endpoint_columns_and_tolerance(self):
        # An exact tie selects the earlier endpoint. The last reading misses
        # its 120-minute tolerance by one nanosecond.
        tol = 120*10**9
        dt = np.r_[history(1, 18), 30*STEP-tol, 30*STEP+tol, 36*STEP+tol, 48*STEP+tol+1]
        s = visit(self.blocks, FIVE, dt, 110.)
        s.values[-4:] = [120.12345678, 180., 130., 140.]
        self.freeze()
        z = torch.arange(24, dtype=torch.float32).repeat(len(self.rows), 1)
        with patch.object(rr, "forward", return_value=(None, z, None, None)):
            result = self.predict()
        report = self.report(result, result.prediction_sha256)
        self.assertEqual(self.rows[0]["future"][5], np.float32(s.values[-4]))
        self.assertTrue(np.isnan(self.rows[0]["future"][23]))
        for mins, col in ((30, 5), (60, 11), (120, 23)):
            labels = [float(r["future"][col]) for r in self.rows if np.isfinite(r["future"][col])]
            estimate = report["cohorts"][FIVE]["horizons"][str(mins)]
            self.assertEqual(estimate["targets"], len(labels))
            if labels:
                y = float(result.predictions[0, col])
                expected = math.sqrt(math.fsum((y - t)**2 for t in labels) / len(labels))
                self.assertAlmostEqual(estimate["rmse"], expected)
            else:
                self.assertIsNone(estimate["rmse"])

    def test_empty_role_and_no_outcomes(self):
        visit(self.blocks, FIVE, history(1, 18), 110.)
        self.freeze("test")
        with patch.object(rr, "forward", side_effect=AssertionError):
            points = self.predict()
            self.assertIsNone(points.predictions)
            report = self.report(points, points.prediction_sha256)
            self.assertEqual(set(report["cohorts"]), DEVELOPMENT)
            self.assertEqual(report["origins"], 0)
            for item in report["cohorts"].values():
                self.assertTrue(all(not h["supported"] for h in item["horizons"].values()))
        with patch.object(rr, "forward", side_effect=zero) as run:
            p = self.predict(role="holdout")
            output = self.report(p, p.prediction_sha256, role="holdout")
            self.assertEqual(run.call_count, 1)
            self.assertEqual(output["origins"], 1)
            item = output["cohorts"][FIVE]
            self.assertEqual(item["eligible"], dict(origins=1, people=1, visits=1))
            self.assertTrue(all(h["rmse"] is None for h in item["horizons"].values()))
        with self.assertRaises(ValueError):
            self.report(points, points.prediction_sha256, role="holdout")

    def test_repeatability_and_independent_receipts(self):
        visit(self.blocks, "Ohio2018", np.delete(np.arange(76), 2)*STEP, 110., role="test")
        self.freeze("test")
        points = self.predict()
        receipt = points.prediction_sha256
        self.assertEqual(receipt, self.predict().prediction_sha256)
        report = self.report(points, receipt)
        self.assertEqual(report["cohorts"]["Ohio"]["eligible"]["origins"], 2)
        changed = points.predictions.copy()
        changed[-1, 0] += 1.
        changed.flags.writeable = False
        for forged, expected in ((points, "f"*64), (replace(points, predictions=changed), receipt),
                                 (replace(points, predictions=points.predictions.copy()), receipt),
                                 (replace(points, prediction_sha256="e"*64), "e"*64)):
            with self.assertRaises(ValueError):
                self.report(forged, expected)
        self.blocks["validation"][0].values[0] += 1.
        with self.assertRaises(ValueError):
            self.report(points, receipt)

    def test_plan_schedule_and_runtime_fail_closed(self):
        visit(self.blocks, FIVE, history(1, 18), 110.)
        design = self.freeze()
        for field, value in (("seed", 42.), ("seed", 43), ("include_metadata", 1),
                             ("channel_tokens", 1), ("encoder_layers", True), ("sigma", 2),
                             ("mode", "none"), ("optimize_alarms", False), ("batch_size", 16),
                             ("ablation", "no_metadata"), ("token_size", 32)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(design, plan=replace(SMALL, **{field: value})).digest()
        for change in (dict(update=SMALL.cycle_updates-1), dict(best_update=True),
                       dict(best_update=SMALL.batches_per_epoch+1), dict(update=SMALL.max_updates+1)):
            with self.assertRaises(ValueError):
                replace(design, primary=replace(self.selection, **change)).digest()
        with patch.object(rr, "forward", side_effect=AssertionError):
            for change in (dict(device="cuda:0"), dict(device="cuda"), dict(role="train"),
                           dict(purpose="outer_frozen"), dict(split="f"*64),
                           dict(expected_design_sha256="b"*64)):
                with self.assertRaises(ValueError):
                    self.predict(**change)
            gpu = replace(design, device="cuda:0")
            with patch("torch.cuda.is_available", return_value=False), self.assertRaises(ValueError):
                self.predict(design=gpu, expected_design_sha256=gpu.digest(), device="cuda:0")

    def test_source_selection_and_scaler_drift(self):
        visit(self.blocks, FIVE, history(1, 18), 110.)
        d = self.freeze()
        bad = "e"*64
        variants = [replace(d, **{k: bad}) for k in
                    ("inputs", "scaler_sha256", "content_sha256", "holdout_coverage_sha256")]
        variants += [replace(d, primary=replace(d.primary, **{k: bad})) for k in
                     ("package_sha256", "latest_sha256", "best_sha256", "validation_digest")]
        variants += [replace(d, primary=replace(d.primary, best_update=2*SMALL.batches_per_epoch)),
                     replace(d, train_windows=1), replace(d, validation_windows=1),
                     replace(d, plan=replace(SMALL, mode="cgm"))]
        with patch.object(rr, "forward", side_effect=AssertionError):
            for candidate in variants:
                with self.assertRaises(ValueError):
                    self.predict(design=candidate, expected_design_sha256=candidate.digest())
            with self.assertRaises(ValueError):
                self.predict(design=replace(d, test_coverage_sha256=bad))
        for field in ("source", "scaler"):
            target = deepcopy(self.verified)
            self.verified = target

            def change(model, inputs):
                if field == "source":
                    self.blocks["train"][0].values[0] += 1.
                else:
                    target.validation.stats.mean[0] += 1.
                return zero(model, inputs)

            with patch.object(rr, "forward", side_effect=change) as run, self.assertRaises(ValueError):
                self.predict()
            self.assertEqual(run.call_count, 1)
            if field == "source":
                self.blocks["train"][0].values[0] -= 1.

    def test_checkpoint_metadata_type_drift_and_support(self):
        d = self.freeze()
        with TemporaryDirectory() as tmp, patch.object(rr, "forward", side_effect=AssertionError):
            original = self.root
            self.root = Path(tmp)
            (self.root/"best.pt").write_bytes((original/"best.pt").read_bytes())
            for drift in ("type", "counts", "schedule"):
                state = torch.load(original/"latest.pt", weights_only=True, map_location="cpu")
                if drift == "type":
                    state["config"]["plan"]["seed"] = 42.
                elif drift == "counts":
                    state["history"][-1]["cohorts"]["Ohio"]["windows"][0] += 1
                else:
                    state["history"].pop(1)
                torch.save(state, self.root/"latest.pt")
                changed = replace(d, primary=replace(d.primary, latest_sha256=pin(self.root/"latest.pt")))
                with self.subTest(drift=drift), self.assertRaises(ValueError):
                    self.predict(design=changed, expected_design_sha256=changed.digest())

    def test_dropped_tail_order_and_invalid_point_outputs(self):
        visit(self.blocks, FIVE, np.delete(np.arange(76), 2)*STEP, 115., visit="v")
        self.freeze()
        for options in (dict(drop_last=True), dict(sampler=[1, 0])):
            def altered(rows, **kwargs):
                return DataLoader(rows, **kwargs, **options)

            with patch.object(rr, "DataLoader", side_effect=altered), self.assertRaises(ValueError):
                self.predict()
        for point in (torch.zeros(2, 23), torch.zeros(2, 24).double(), torch.full((2, 24), torch.nan)):
            with patch.object(rr, "forward", return_value=(None, point, None, None)), \
                    self.assertRaises(ValueError):
                self.predict()


if __name__ == "__main__":
    unittest.main()
