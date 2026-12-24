"""Authentic shapes, generated records and no access to real checkpoints."""
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

import test_outer_family as toy
from data.windows import Settings
from trainers import verified_forecasts as vf
from trainers.frozen_outer_linear import _LinearBinding, _LinearPoints
from trainers.frozen_outer_points import _FrozenPoints, _PointBinding
from trainers.native import lstm_plan
from trainers.native_pilot import PLAN
from trainers.native_run import input_digest
from trainers.outer_chronos import full_prediction_digest
from trainers.outer_family import outer_support_pin
from trainers.outer_forecasts import _participant_stats
from trainers.verified_validation import _scaler


def make_pin(letter, validation):
    return vf.SelectionPin("a"*64, "b"*64, letter*64, validation*64, 166258, 83129)


def fake_population(rows, design):
    role = rows.partition
    pin = getattr(design, role)
    result = {}
    loader = list(DataLoader(rows, batch_size=23))
    plans = dict(primary=PLAN, matched=replace(PLAN, mode="none", architecture="matched"),
                 lstm=lstm_plan(PLAN))
    for level, key in enumerate(("primary", "matched", "lstm", "global_linear",
                                 "persistence", "local_linear"), 1):
        if key == "local_linear" and role != "test":
            continue
        batches = [(x, torch.nan_to_num(x["future"]) + level) for x in loader]
        people = tuple(_participant_stats(rows, batches))
        y = torch.cat([p for _, p in batches]).numpy()
        if key in plans:
            s = getattr(design, key)
            setting = replace(Settings(), mask_probability=0.) if key == "lstm" else Settings()
            y.flags.writeable = False
            b = _PointBinding(role, plans[key], setting, split=design.split, inputs=design.inputs,
                              train_windows=design.train_windows, validation_windows=design.validation_windows,
                              outer_inputs=pin.inputs, outer_windows=len(rows),
                              array_sha256=full_prediction_digest(y, expected_inputs=pin.inputs),
                              batch_size=32, device="cpu", **asdict(s))
            # A stale aggregate must have no effect on recomputed results.
            result[key] = _FrozenPoints({"score": 9999}, people, y, b, b.digest())
        else:
            source = vf._LINEAR[key]
            y = y[:, [5, 11, 23]].astype(np.float32 if source == "persistence" else np.float64)
            y.flags.writeable = False
            b = _LinearBinding(role, source, 4096, design.linear_artifact_sha256, design.split,
                               design.inputs, design.linear_fit_source, design.scaler_sha256,
                               pin.inputs, pin.support_sha256, len(rows))
            result[key] = _LinearPoints({}, people, y, b, b.digest(y))
    return vf.ForecastPopulation(rows, result)


class LockedForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(toy, "CFG", Settings()):
            rows = {p: toy.adapter(p) for p in ("test", "holdout")}
        pop = {p: vf.PopulationPin(input_digest(r.data), outer_support_pin(r, partition=p),
                                   len(r)) for p, r in rows.items()}
        cls.design = vf.FamilyDesign("1"*64, "2"*64, _scaler(rows["test"].data.stats), 25000,
                                     1500, "full", make_pin("c", "d"), make_pin("e", "d"),
                                     make_pin("f", "0"), "6"*64, "7"*64, **pop)
        cls.data = {p: fake_population(r, cls.design) for p, r in rows.items()}
        cls.receipts = {p: {k: x.prediction_sha256 for k, x in pop.points.items()}
                        for p, pop in cls.data.items()}

    def call(self, **changes):
        params = dict(design=self.design, expected_design_sha256=self.design.digest(),
                      prediction_pins=self.receipts, purpose="outer_frozen", **self.data)
        return vf.verified_forecasts(**(params | changes))

    def test_macro_uses_actual_points_and_no_private_fields(self):
        out = self.call()
        family = out["family"]
        self.assertEqual(family["family_size"], 9)
        for x in family["contrasts"]:
            self.assertAlmostEqual(x["macro"]["mean"]["difference"],
                                   {"matched": -1., "lstm": -2., "global_linear": -3.}[x["comparator"]])
        self.assertEqual(set(out["descriptive"]["holdout"]), {"persistence"})
        self.assertAlmostEqual(out["absolute"]["temporal"]["primary"]["macro"]["60"]["mae"], 1.)
        self.assertAlmostEqual(out["descriptive"]["participant"]["local_linear"]
                               ["macro"]["mean"]["difference"], -5.)
        text = json.dumps(out, allow_nan=False)
        for value in ("private-a", "private-b", "private-c", self.design.inputs, "origin_fingerprint"):
            self.assertNotIn(value, text)

    def reject(self, **kw):
        with patch.object(vf, "outer_family") as compare, self.assertRaises(ValueError):
            self.call(**kw)
        compare.assert_not_called()

    def test_swapped_roles_even_if_point_receipts_swapped(self):
        for a, b in [("primary", "matched"), ("global_linear", "persistence"),
                     ("global_linear", "local_linear")]:
            p = self.data["test"]
            edit = dict(p.points)
            edit[a], edit[b] = edit[b], edit[a]
            wrong = {k: v.prediction_sha256 for k, v in edit.items()}
            self.reject(test=replace(p, points=edit), prediction_pins=self.receipts | {"test": wrong})

    def test_substituted_errors_support_or_identity(self):
        pop = self.data["holdout"]
        base = pop.points["global_linear"]
        for new in (pop.points["persistence"].participants, base.participants[:-1],
                    (replace(base.participants[0], squared_error_sum=0.),) + base.participants[1:]):
            self.reject(holdout=replace(pop, points=pop.points | {
                "global_linear": replace(base, participants=new)}))
        self.reject(holdout=replace(pop, points=pop.points | {"local_linear": base}))
        self.reject(design=replace(self.design, primary_mode="cgm"))
        self.reject(expected_design_sha256="a"*64)
        self.reject(test=self.data["holdout"])
        self.reject(purpose="validation_frozen")
        self.reject(prediction_pins=self.receipts | {"test": self.receipts["holdout"]})

    def test_changed_private_points_and_misordered_validation(self):
        pop = self.data["test"]
        for key in ("primary", "global_linear"):
            p = pop.points[key]
            y = p.predictions[::-1].copy()
            y.flags.writeable = False
            self.reject(test=replace(pop, points=pop.points | {key: replace(p, predictions=y)}))
        with patch.object(toy, "CFG", Settings()):
            rows = toy.adapter("test", reverse=True)
        self.assertEqual(outer_support_pin(rows, partition="test"), self.design.test.support_sha256)
        self.reject(test=replace(pop, rows=rows))
        s = replace(self.design.primary, best_update=12)
        design = replace(self.design, primary=s)
        self.reject(design=design, expected_design_sha256=design.digest())
