"""Generated visits, locked CPU stream and common-support estimands only."""
from dataclasses import replace
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

import test_outer_family as toy
from data.windows import Settings
from test_chronos_locked import Toy
from test_verified_forecasts import fake_population, make_pin
from trainers import chronos_comparison as cc
from trainers.chronos_receipt import freeze_chronos, MODEL_REVISION, WEIGHTS_SHA256
from trainers.native_run import input_digest
from trainers.outer_chronos import outer_sample
from trainers.outer_family import outer_support_pin
from trainers.verified_forecasts import FamilyDesign, PopulationPin
from trainers.verified_validation import _scaler


class SampledForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Mix visit order, a participant straddling Ohio releases, missing
        # horizons, more than 128 eligible rows and singleton outcome cells.
        def longer(name, role, person, n):
            return original(name, role, person, 212 if name == "Ohio2020" and n == 64 else n)
        original = toy.series
        with patch.object(toy, "CFG", Settings()), patch.object(toy, "series", longer):
            rows = {role: toy.adapter(role, reverse=True) for role in ("test", "holdout")}
        pop = {k: PopulationPin(input_digest(r.data), outer_support_pin(r, partition=k),
                                len(r)) for k, r in rows.items()}
        design = FamilyDesign("1"*64, "2"*64, _scaler(rows["test"].data.stats), 25000,
                              1500, "full", make_pin("c", "d"), make_pin("e", "d"),
                              make_pin("f", "0"), "6"*64, "7"*64, **pop)
        frozen = {k: fake_population(r, design) for k, r in rows.items()}
        samples = {k: outer_sample(r, expected_inputs=pop[k].inputs) for k, r in rows.items()}
        protocol = cc.ChronosProtocol(
            "a"*64, "b"*64, "cpu", samples["test"].binding, samples["holdout"].binding)
        runs = {k: {h: freeze_chronos(
                    Toy(), r, samples[k], purpose="outer_frozen", partition=k,
                    expected_inputs=pop[k].inputs, expected_sample=samples[k].binding,
                    history=h, device="cpu", model_revision=MODEL_REVISION,
                    weights_sha256=WEIGHTS_SHA256, source_sha256=protocol.source_sha256,
                    environment_sha256=protocol.environment_sha256)
                    for h in (512, 6)} for k, r in rows.items()}
        cls.args = dict(purpose="outer_frozen", design=design, protocol=protocol,
                        expected_protocol_sha256=protocol.digest(design), runs=runs,
                        prediction_pins={k: {s: p.prediction_sha256 for s, p in v.points.items()}
                                         for k, v in frozen.items()},
                        chronos_pins={k: {h: p.prediction_sha256 for h, p in v.items()}
                                      for k, v in runs.items()}, **frozen)
        cls.samples = samples

    def test_common_support_and_contrast(self):
        result = cc.chronos_comparison(**self.args)
        self.assertEqual(set(result["settings"]), {"temporal", "participant", "holdout"})
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("private-", encoded)
        self.assertNotIn("p_value", encoded)
        self.assertNotIn("sha256", encoded)
        for name, report in result["settings"].items():
            combined = report["absolute"]
            self.assertEqual("local_linear" in combined, name != "holdout")
            diffs = report["primary_minus_comparator"]
            for method, expected in (("matched", -1.), ("lstm", -2.), ("global_linear", -3.)):
                self.assertAlmostEqual(diffs[method]["macro"]["mean"]["difference"], expected)
            for arm in ("chronos_6", "chronos_512"):
                for cohort, block in combined[arm]["cohorts"].items():
                    self.assertEqual(block["windows"], combined["primary"]["cohorts"][cohort]["windows"])
                    self.assertEqual(len(set(block["windows"])), 1)
                    self.assertIsNone(block["mean"]["ci95"])
        ohio = result["settings"]["temporal"]["absolute"]["primary"]["cohorts"]["Ohio"]
        self.assertEqual(ohio["windows"], [128]*3)
        self.assertEqual(ohio["people"], [1]*3)
        self.assertLess(result["coverage"]["test"]["sampled_participants"],
                        result["coverage"]["test"]["original_participants"])

    def test_native_labels_and_sample_alignment(self):
        pop = self.args["test"]
        sample = self.samples["test"]
        self.assertNotEqual(tuple(sorted(sample.indices)), sample.indices)
        target, _ = cc._references(pop.rows, sample)
        actual = np.stack([np.asarray(pop.rows[i]["future"])[[5, 11, 23]]
                           for i in sample.indices])
        np.testing.assert_array_equal(target, actual)
        ix = [j for j,i in enumerate(sample.indices)
              if pop.rows[i]["dataset"].startswith("Ohio")]
        y = self.args["runs"]["test"][512].predictions[ix, 11]
        truth = actual[ix, 1]
        expected = math.sqrt(np.mean((y.astype(float) - truth)**2))
        result = cc.chronos_comparison(**self.args)
        table = result["settings"]["temporal"]["absolute"]["chronos_512"]
        self.assertAlmostEqual(table["cohorts"]["Ohio"]["60"]["rmse"], expected)

    def test_reject_wrong_or_incomplete_streams(self):
        a = self.args
        valid, pins = a["runs"]["test"], a["chronos_pins"]["test"]
        def bad_runs(changes):
            return a["runs"] | {"test": changes}
        for change in [
            dict(purpose="validation"), dict(expected_protocol_sha256="9"*64),
            dict(runs=bad_runs({6: valid[6]})),
            dict(runs=bad_runs({6: valid[512], 512: valid[6]})),
            dict(runs=bad_runs(a["runs"]["holdout"])),
            dict(runs=bad_runs({6.0: valid[6], 512: valid[512]})),
            dict(runs=bad_runs(valid | {6: replace(valid[6], predictions=valid[6].predictions[::-1])})),
            dict(chronos_pins=a["chronos_pins"] | {"test": pins | {512: "0"*64}}),
            dict(prediction_pins=a["prediction_pins"] | {"test": {}}),
            dict(test=a["holdout"]),
        ]:
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                cc.chronos_comparison(**(a | change))
        for field in ("environment_sha256", "source_sha256", "device", "test"):
            value = "cuda:0" if field == "device" else "c"*64
            protocol = replace(a["protocol"], **{field: value})
            changed = dict(protocol=protocol, expected_protocol_sha256=protocol.digest(a["design"]))
            with self.subTest(field=field), self.assertRaises(ValueError):
                cc.chronos_comparison(**(a | changed))
