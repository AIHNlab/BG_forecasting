"""Generated pack, mocked CUDA and fit. No training or external sources."""
from copy import copy, deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.native_pilot import PLAN, synthetic
from trainers.native_run import Selection, input_digest
from train_development import run


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.arm = Path(tmp.name) / "arm"
        self.pack = Path(tmp.name) / "pack.npz"
        self.digest = "a" * 64
        blocks = {}
        for windows in synthetic(count=32):
            group = []
            for name in sorted(DEVELOPMENT):
                s = copy(windows.series[0])
                d = "Ohio2018" if name == "Ohio" else name
                s.record = replace(s.record, dataset=d)
                s.cohort, s.cadence = name, s.record.cadence // 5
                group.append(s)
            blocks[windows.partition] = group
        write_pack(blocks, self.digest, self.pack)
        data = datasets(read_pack(self.pack, self.digest))
        self.inputs = input_digest(data["train"], data["validation"])
        self.device = self.mock("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4090")
        self.count = self.mock("torch.cuda.device_count", return_value=1)
        self.mock("torch.cuda.is_available", return_value=True)
        self.mock("torch.backends.cuda", new=SimpleNamespace(matmul=SimpleNamespace()))
        self.mock("torch.backends.cudnn", new=SimpleNamespace())
        self.fit = self.mock("trainers.native.fit", side_effect=self.save)

    def mock(self, name, **kwargs):
        p = patch(name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def args(self, start=0, until=25000, mode="full"):
        return ["--pack", str(self.pack), "--digest", self.digest, "--input-digest", self.inputs,
                "--mode", mode, "--output", str(self.arm), "--until", str(until), "--start", str(start)]

    def save(self, train, val, plan, directory, **kw):
        self.assertEqual(kw["checkpoint_every"], 25000)
        self.assertEqual(kw["device"], "cuda:0")
        self.assertEqual(kw["resume"], directory.exists())
        self.assertEqual(kw["expected"], DEVELOPMENT)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertTrue(torch.backends.cudnn.deterministic)
        directory.mkdir(exist_ok=True)
        config = dict(plan=asdict(plan), split=kw["digest"], inputs=self.inputs,
                      train_windows=len(train), validation_windows=len(val),
                      stats=train.stats.state(), settings=asdict(train.cfg))
        update = kw["until_update"]
        selection, history, best = Selection(), [], None
        model = {"weight": torch.ones(1)}
        steps = list(range(plan.batches_per_epoch, update + 1, plan.batches_per_epoch))
        if update == plan.cycle_updates:
            steps.append(update)
        for step in steps:
            cycle = step == plan.cycle_updates
            row = dict(update=step, cycle_end=cycle, score=1.,
                       cohorts={c: dict(windows=[1, 2, 3]) for c in DEVELOPMENT})
            history.append(row)
            if selection.observe(1., step, cycle_end=cycle, patience=1, min_delta=.05):
                best = dict(**config, update=step, report=row, model=deepcopy(model))
        torch.save(dict(config=config, status="paused", update=update, draws=32*update,
                        selection=asdict(selection), history=history, best=best,
                        model=model, performance=[dict(update=update, loss=1.)]),
                   directory / "latest.pt")
        if best is not None:
            torch.save(best, directory / "best.pt")
        return None, history

    def test_new_resume_and_validation(self):
        for mode in ("full", "cgm"):
            self.arm = self.arm.parent / mode
            self.assertEqual(run(self.args(mode=mode))["validations"], 0)
            result = run(self.args(25000, 90000, mode))
            self.assertEqual(result, dict(mode=mode, start=25000, update=90000,
                                          validations=1, train_windows=288, validation_windows=288))
            self.assertEqual(self.fit.call_args.args[2], replace(PLAN, mode=mode))

    def test_first_cycle_end_and_already_reached_target(self):
        result = run(self.args(until=1662500))
        self.assertEqual(result["validations"], 20)
        self.fit.reset_mock()
        with self.assertRaises(ValueError):
            run(self.args(1650000, 1662500))
        self.fit.assert_not_called()

    def test_guards(self):
        for args in (self.args(-1), self.args(0, 1662501), self.args(12, 12), self.args(1)):
            with self.assertRaises(ValueError):
                run(args)
        for index in (3, 5):
            args = self.args()
            args[index] = "b"*64
            with self.assertRaises(ValueError):
                run(args)
        with patch("pipeline.native_pack.read_pack") as reader:
            for count, name in ((0, ""), (2, "NVIDIA GeForce RTX 4090"), (1, "RTX 2060")):
                self.count.return_value, self.device.return_value = count, name
                with self.assertRaises(ValueError):
                    run(self.args())
            reader.assert_not_called()
        self.fit.assert_not_called()

    def test_interrupted_checkpoint_pair_requires_recovery(self):
        run(self.args(until=90000))
        self.fit.reset_mock()
        latest = self.arm / "latest.pt"
        best = self.arm / "best.pt"
        saved = latest.read_bytes()
        best.rename(self.arm / "interrupted.pt")
        with self.assertRaises(ValueError):
            run(self.args(90000, 91000))
        self.assertFalse(best.exists())
        stale = torch.load(self.arm / "interrupted.pt", weights_only=True)
        stale["model"]["weight"].zero_()
        torch.save(stale, best)
        before = best.read_bytes()
        with self.assertRaises(ValueError):
            run(self.args(90000, 91000))
        self.assertEqual(latest.read_bytes(), saved)
        self.assertEqual(best.read_bytes(), before)
        self.fit.assert_not_called()

    def test_reject_bad_resume(self):
        run(self.args(until=90000))
        self.fit.reset_mock()
        for args in (self.args(), self.args(89999, 92000), self.args(90000, 92000, "cgm")):
            with self.assertRaises(ValueError):
                run(args)
        path = self.arm / "latest.pt"
        original = torch.load(path, weights_only=True)
        for corrupt in (lambda s: s["history"].clear(),
                        lambda s: s["history"][0].update(score=float("nan")),
                        lambda s: s["model"]["weight"].fill_(float("inf")),
                        lambda s: s["best"]["model"]["weight"].fill_(float("nan")),
                        lambda s: s["config"].update(train_windows=1)):
            state = deepcopy(original)
            corrupt(state)
            torch.save(state, path)
            with self.assertRaises(ValueError):
                run(self.args(90000, 92000))
        self.fit.assert_not_called()

    def test_reject_missing_cohort_and_horizon(self):
        for remove in (True, False):
            blocks = read_pack(self.pack, self.digest)
            if remove:
                blocks["validation"].pop()
            else:
                s = blocks["validation"][0]
                s.origins = s.times[-1:]
                data = datasets(blocks)
                self.inputs = input_digest(data["train"], data["validation"])
            with patch("pipeline.native_pack.read_pack", return_value=blocks), self.assertRaises(ValueError):
                run(self.args())
        self.fit.assert_not_called()
