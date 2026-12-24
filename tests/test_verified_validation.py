"""Small generated development archives only."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.native import lstm_plan, lstm_windows
from trainers.native_pilot import PLAN
from trainers.native_run import input_digest
from trainers.validation_perturbations import validation_view
from trainers.verified_validation import read_verified_validation, reverify_validation


def generated(role, name):
    dataset = "Ohio2018" if name == "Ohio" else name
    r = Recording(dataset, role, "visit", Path(), Clinical(dataset, "type1"))
    ts = pd.date_range("2020-01-01", periods=96, freq=f"{r.cadence}min")
    frame = pd.DataFrame(dict(timestamp=ts, cbg=110. + np.arange(len(ts)),
                              bolus=1., carbInput=10.))
    return Series(r, role, frame, Settings())


class VerifiedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = self.root / "folder/development.npz"
        self.pack.parent.mkdir()
        blocks = {role: [generated(role, name) for name in sorted(DEVELOPMENT)]
                  for role in ("train", "validation")}
        split = "a"*64
        write_pack(blocks, split, self.pack)
        self.blocks = read_pack(self.pack, split)
        data = datasets(self.blocks)
        self.train, self.val = data["train"], data["validation"]
        scaler = json.dumps(self.train.stats.state(), sort_keys=True).encode()
        self.kw = dict(archive_sha256=sha256(self.pack.read_bytes()).hexdigest(),
                       split=split, inputs=input_digest(self.train, self.val),
                       scaler_sha256=sha256(scaler).hexdigest(), train_windows=len(self.train),
                       validation_windows=len(self.val), plan=PLAN)

    def read(self, **changes):
        return read_verified_validation(self.pack, **{**self.kw, **changes})

    def test_architecture_identity(self):
        base = self.read()
        for plan in (PLAN, replace(PLAN, architecture="matched", mode="none"),
                     replace(PLAN, ablation="context_1d"), lstm_plan(PLAN)):
            result = self.read(plan=plan)
            val = result.validation
            self.assertFalse(hasattr(result, "train"))
            self.assertEqual(val.partition, "validation")
            self.assertFalse(val.augment or val.withhold)
            self.assertEqual(result.original_inputs, self.kw["inputs"])
            pair = self.train, self.val
            if plan.architecture == "lstm":
                pair = tuple(map(lstm_windows, pair))
                self.assertNotEqual(result.validation_digest, base.validation_digest)
            self.assertEqual(val.cfg, pair[1].cfg)
            self.assertEqual(result.checkpoint_inputs, input_digest(*pair))
            self.assertEqual(result.original_inputs, result.checkpoint_inputs)
            self.assertEqual({s.cohort for s in val.series}, DEVELOPMENT)
            for field in ("x", "masked", "future", "offsets"):
                np.testing.assert_equal(val[0][field], pair[1][0][field])
            reverify_validation(val, result.validation_digest)

    def test_canonical_withhold(self):
        result = self.read()
        val = result.validation
        self.assertIs(type(val.withhold), list)
        reverify_validation(val, result.validation_digest)
        original = val[0]["x"].copy()
        val.withhold = 0
        self.assertFalse(np.array_equal(original, val[0]["x"]))
        for value in (0, False, (), None, type("Custom", (list,), {})(), np.array([0]), [1]):
            with self.subTest(kind=type(value)), self.assertRaises(ValueError):
                val.withhold = value
                reverify_validation(val, result.validation_digest)

        self.train.withhold = 0
        self.assertEqual(input_digest(self.train, self.val), self.kw["inputs"])
        with patch("trainers.verified_validation.datasets",
                   return_value={"train": self.train, "validation": self.val}), self.assertRaises(ValueError):
            self.read()

    def test_pins_and_counts(self):
        for field in ("archive_sha256", "inputs", "split", "scaler_sha256"):
            for wrong in ("f"*64, "A"*64, "0"*63, None):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.read(**{field: wrong})
        for field in ("train_windows", "validation_windows"):
            for wrong in (True, self.kw[field]+1):
                with self.assertRaises(ValueError):
                    self.read(**{field: wrong})
        with self.assertRaises(ValueError):
            self.read(plan=None)
        with self.pack.open("ab") as f:
            f.write(b"tamper")
        with patch("trainers.verified_validation.read_pack") as parse, self.assertRaises(ValueError):
            self.read()
        parse.assert_not_called()

    def test_no_symlinks_or_special_files(self):
        link, parent = self.root / "link", self.root / "parent"
        link.symlink_to(self.pack)
        parent.symlink_to(self.pack.parent)
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        for path in (link, parent / self.pack.name, fifo, self.pack.parent):
            with self.assertRaises((ValueError, OSError)):
                read_verified_validation(path, **self.kw)

    def test_structure_and_separation(self):
        for problem in ("missing", "partition", "holdout", "overlap", "settings"):
            blocks = deepcopy(self.blocks)
            s = blocks["validation"][0]
            if problem == "missing":
                blocks["validation"].pop()
            elif problem == "partition":
                s.partition = "test"
            elif problem == "holdout":
                s.record = replace(s.record, dataset="Shanghai_T1DM")
            elif problem == "overlap":
                s.record = blocks["train"][0].record
            else:
                s.cfg = replace(s.cfg, seed=43)
            with patch("trainers.verified_validation.read_pack", return_value=blocks), \
                    self.subTest(problem=problem), self.assertRaises(ValueError):
                self.read()

    def test_pure_pre_prediction_check(self):
        result = self.read()
        pin = result.validation_digest
        self.pack.unlink()
        reverify_validation(result.validation, pin)
        for change in ("order", "glucose", "event", "padding", "index", "scaler",
                       "settings", "augment", "role", "scenario"):
            val = deepcopy(result.validation)
            s = val.series[0]
            if change == "order":
                val.series.reverse()
            elif change == "glucose":
                s.values[0] += 1
            elif change == "event":
                s.events["bolus"][2][0] += 1
            elif change == "padding":
                s.start[0] -= 1
            elif change == "index":
                val.ends[0] -= 1
            elif change == "scaler":
                val.stats.mean[0] += 1
            elif change == "settings":
                val = lstm_windows(val)
            elif change == "augment":
                val.augment = True
            elif change == "role":
                s.partition = "holdout"
            else:
                val = validation_view(val, "no_bolus")
            with self.subTest(change=change), self.assertRaises(ValueError):
                reverify_validation(val, pin)
