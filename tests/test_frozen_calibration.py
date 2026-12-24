"""Synthetic, private calibration snapshot replay. No accelerator access."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import write_pack, read_pack
from trainers.alarm_policy import load_policy, PolicyBinding
from trainers.frozen_calibration import calibrate_snapshot, _replay_error
from trainers.native import build, evaluate
from trainers.native_pilot import PLAN
from trainers.native_run import Selection, input_digest
from trainers.validation_predictions import PRIMARY
from trainers.verified_validation import read_verified_validation


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def series(cohort, role):
    dataset = "Ohio2018" if cohort == "Ohio" else cohort
    record = Recording(dataset, role, "source", Path(),
                       Clinical(dataset, "type1" if cohort in PRIMARY else "type2"))
    values = np.full(80, 115.)
    values[32:37] = 62.
    values[49:53] = 197.
    times = pd.date_range("2024-02-03", periods=len(values), freq=f"{record.cadence}min")
    return Series(record, role, pd.DataFrame(dict(timestamp=times, cbg=values)), Settings())


class TestCalibrate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        path = cls.root = Path(tmp.name)
        split = "d"*64
        plan = replace(PLAN, encoder_layers=1, token_size=16)
        blocks = {role:[series(c,role) for c in sorted(DEVELOPMENT)]
                  for role in ("train", "validation")}
        pack = path/"generated.npz"
        write_pack(blocks, split, pack)
        data = datasets(read_pack(pack, split))
        train, val = data["train"], data["validation"]
        inputs = input_digest(train, val)
        scaler = sha256(json.dumps(train.stats.state(), sort_keys=True).encode()).hexdigest()
        shared = dict(plan=plan, split=split, inputs=inputs, train_windows=len(train),
                      validation_windows=len(val))
        cls.verified = read_verified_validation(pack, archive_sha256=pin(pack),
                                               scaler_sha256=scaler, **shared)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = build(val, plan)
            metrics = evaluate(model, val, plan.batch_size, expected=DEVELOPMENT)
        selected = plan.batches_per_epoch
        step = selected + 3
        config = dict(shared, plan=asdict(plan), package_sha256="a"*64, objective=plan.objective,
                      settings=asdict(val.cfg), stats=val.stats.state())
        cls.report = report = dict(update=selected, cycle_end=False, **metrics)
        selection = Selection()
        selection.observe(report["score"], selected, cycle_end=False, patience=1, min_delta=.05)
        weights = model.state_dict()
        best = dict(config, update=selected, epoch=0, draws=selected*plan.batch_size,
                    report=report, model=weights)
        latest = dict(config=config, status="paused", update=step, draws=step*plan.batch_size,
                      best=best, model=weights, performance=[dict(update=step)],
                      history=[report], selection=asdict(selection))
        torch.save(latest, path/"latest.pt")
        torch.save(best, path/"best.pt")
        cls.kw = dict(shared, purpose="validation_frozen", package_sha256="a"*64,
                      latest_sha256=pin(path/"latest.pt"), best_sha256=pin(path/"best.pt"),
                      update=step, best_update=selected,
                      validation_digest=cls.verified.validation_digest)

    def test_end_to_end(self):
        d = self.root/"policies"
        out = calibrate_snapshot(self.root, self.verified, d, **self.kw)
        self.assertEqual(len(out["policies"]), 6)
        self.assertEqual(len(list(d.iterdir())), 6)
        self.assertEqual(out["replay"]["max_glucose_delta"], 0.)
        self.assertNotIn("participants", out)
        for name, receipt in out["policies"].items():
            b = PolicyBinding(**receipt["binding"])
            self.assertEqual(b.checkpoint_sha256, self.kw["best_sha256"])
            self.assertEqual(b.validation_input_digest, self.kw["validation_digest"])
            policy = load_policy(d/name, binding=b, expected_sha256=receipt["sha256"])
            self.assertEqual(policy.cutoff, receipt["cutoff"])
        with self.assertRaises(ValueError):
            calibrate_snapshot(self.root, self.verified, d, **self.kw)

    def test_mismatched_role_and_checkpoint(self):
        d = self.root/"reject"
        for change in (dict(purpose="outer_frozen"), dict(latest_sha256="b"*64),
                       dict(best_sha256="d"*64), dict(inputs="c"*64), dict(device="cpu:1"),
                       dict(plan=replace(self.kw["plan"], mode="cgm")),
                       dict(validation_digest="5"*64), dict(best_update=3)):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                calibrate_snapshot(self.root, self.verified, d, **dict(self.kw, **change))
            self.assertFalse(d.exists())

    def test_unreconciled_replay(self):
        for update in (dict(score=self.report["score"]+.005), dict(alarm_bce=[0.,0.])):
            with self.assertRaises(ValueError):
                _replay_error(dict(self.report, **update), self.report)
