"""Generated inputs, mocked H100 CLI, and a real small CPU checkpoint."""
from contextlib import redirect_stderr
from copy import copy
from dataclasses import asdict, replace
from hashlib import sha256
from io import StringIO
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import matched_pilot
import train_development
from data.windows import Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.native import fit, lstm_plan
from trainers.native_pilot import PLAN, synthetic
from trainers.native_run import Selection, input_digest
from trainers.stage_c import LauncherParser
from train_matched import matched_history, run


class MatchedCLITests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.arm, self.pack = root / "arm", root / "data.npz"
        self.digest = "d" * 64
        blocks = {}
        for windows in synthetic(count=32):
            group = []
            for name in sorted(DEVELOPMENT):
                s = copy(windows.series[0])
                s.record = replace(s.record, dataset="Ohio2018" if name == "Ohio" else name)
                s.cohort, s.cadence = name, s.record.cadence // 5
                group.append(s)
            blocks[windows.partition] = group
        write_pack(blocks, self.digest, self.pack)
        data = datasets(read_pack(self.pack, self.digest))
        self.inputs = input_digest(data["train"], data["validation"])
        (root / "INPUT_SHA256").write_text(sha256(self.pack.read_bytes()).hexdigest())
        self.source = root / "source"
        (self.source / "trainers").mkdir(parents=True)
        lines = []
        for module in ("train_matched", "matched_pilot", "trainers.native"):
            path = self.source / (module.replace(".", "/") + ".py")
            path.write_bytes(module.encode())
            lines.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}\n")
            self.mock(module + ".__file__", new=str(path))
        manifest = "".join(lines).encode()
        (root / "SHA256SUMS").write_bytes(manifest)
        self.package = sha256(manifest).hexdigest()
        env = patch.dict(os.environ, SLURM_JOB_ID="123", TMPDIR=str(root))
        env.start()
        self.addCleanup(env.stop)
        self.device = self.mock("torch.cuda.get_device_name", return_value="NVIDIA H100 80GB HBM3")
        self.count = self.mock("torch.cuda.device_count", return_value=1)
        self.mock("torch.cuda.is_available", return_value=True)
        self.mock("torch.backends.cuda", new=SimpleNamespace(matmul=SimpleNamespace()))
        self.mock("torch.backends.cudnn", new=SimpleNamespace())
        self.fit = self.mock("trainers.native.fit", side_effect=self.save)

    def mock(self, name, **kwargs):
        p = patch(name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def args(self, start, until):
        return ["--pack", str(self.pack), "--digest", self.digest, "--input-digest", self.inputs,
                "--output", str(self.arm), "--start", str(start), "--until", str(until)]

    def pilot_args(self, architecture="matched"):
        target = self.pack.parent / ("result-lstm" if architecture == "lstm" else "result")
        return self.args(0, 1)[:6] + ["--output", str(target), "--architecture", architecture,
                                     "--expected-sample-size", str(len(DEVELOPMENT) * 16)]

    def save(self, train, val, plan, path, **kw):
        if path.name == "lstm":
            self.assertEqual(plan, lstm_plan(PLAN))
            self.assertEqual(train.cfg.mask_probability, 0.)
            self.assertEqual(val.cfg.mask_probability, 0.)
            self.assertFalse(train[0]["masked"].any())
        else:
            self.assertEqual(plan, replace(PLAN, architecture="matched", mode="none"))
            self.assertEqual(train.cfg, Settings())
        self.assertEqual(kw["resume"], path.exists())
        self.assertEqual(kw["device"], "cuda:0")
        self.assertEqual(kw["checkpoint_every"], 25000)
        self.assertEqual(kw["expected"], DEVELOPMENT)
        self.assertTrue(train.augment and not val.augment)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertTrue(torch.backends.cudnn.deterministic)
        path.mkdir(exist_ok=True)
        config = dict(plan=asdict(plan), split=kw["digest"], inputs=self.inputs,
                      train_windows=len(train), validation_windows=len(val),
                      stats=train.stats.state(), settings=asdict(train.cfg),
                      package_sha256=self.package, objective="point-only-v1",
                      device="cuda:0", gpu=self.device.return_value, cuda=torch.version.cuda)
        update = kw["until_update"]
        steps = list(range(plan.batches_per_epoch, update + 1, plan.batches_per_epoch))
        if update == plan.cycle_updates:
            steps.append(update)
        model = {"weight": torch.ones(2)}
        selection, history, best = Selection(), [], None
        for step in steps:
            cycle = step == plan.cycle_updates
            row = dict(update=step, cycle_end=cycle, score=1., alarm_bce=None, rmse=[1.]*3,
                       cohorts={c: dict(windows=[2]*3, people=[1]*3, rmse=[1.]*3,
                                        mae=[1.]*3) for c in DEVELOPMENT})
            history.append(row)
            if selection.observe(1., step, cycle_end=cycle, patience=1, min_delta=.05):
                best = dict(**config, update=step, report=row, model=model)
        torch.save(dict(config=config, history=history, status="paused", model=model, best=best,
                        update=update, draws=update*32, selection=asdict(selection),
                        performance=[dict(update=update, loss=1.)]), path / "latest.pt")
        if best:
            torch.save(best, path / "best.pt")
        return None, history

    def test_segments_and_cycle_end(self):
        for start, until, checks in ((0, 731, 0), (731, 83129, 1), (83129, 83133, 1),
                                     (83133, 1662500, 20)):
            result = run(self.args(start, until))
            self.assertEqual(result, dict(architecture="matched", mode="none", start=start,
                                          update=until, validations=checks,
                                          train_windows=288, validation_windows=288))

    @patch.dict("os.environ", SLURM_JOB_ID="", BG_LOCAL_LSTM_GPU="example accelerator")
    def test_explicit_local_device_lstm_only(self):
        args = ["--local-lstm"]
        with self.assertRaises(ValueError):
            run(self.args(0, 10) + args)
        self.device.return_value = "example accelerator"
        with self.assertRaises(ValueError):
            run(self.args(0, 10) + args)
        self.arm = self.arm.parent / "arms" / "lstm"
        self.arm.parent.mkdir()
        opt = ["--architecture", "lstm"]
        with self.assertRaises(ValueError):
            run(self.args(0, 10) + opt)
        for name in ("", "different device"):
            with patch.dict("os.environ", BG_LOCAL_LSTM_GPU=name), self.assertRaises(ValueError):
                run(self.args(0, 10) + opt + args)
        with patch.dict("os.environ", SLURM_JOB_ID="1"), self.assertRaises(ValueError):
            run(self.args(0, 10) + opt + args)
        self.fit.assert_not_called()
        self.assertEqual(run(self.args(0, 10) + opt + args)["architecture"], "lstm")

    def test_singleton_options_reject_mixed_forms_before_work(self):
        bench = self.mock("matched_pilot.benchmark")
        train = self.args(0, 1)
        for launcher, args, repeated in (
            (run, train, ["--until=1662500"]),
            (run, train[:-2] + ["--until=1"], ["--until", "1662500"]),
            (train_development.run, train + ["--mode", "full"], ["--until=1662500"]),
            (train_development.run, train + ["--mode", "full"], ["--mode=cgm"]),
            (run, train, ["--start=0"]),
            (run, train, ["--digest", self.digest]),
            (run, train, ["--local-lstm", "--local-lstm"]),
            (matched_pilot.run, self.pilot_args(), ["--architecture=lstm"]),
            (matched_pilot.run, self.pilot_args(), ["--expected-sample-size=1"]),
        ):
            with self.subTest(launcher=launcher.__module__, option=repeated), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as rejected:
                    launcher(args + repeated)
                self.assertEqual(rejected.exception.code, 2)
        self.fit.assert_not_called()
        bench.assert_not_called()
        self.device.assert_not_called()
        self.assertEqual(run(train[:-2] + ["--until=1"])["update"], 1)

    def test_aliases_share_the_same_bound(self):
        parser = LauncherParser()
        parser.add_argument("--until", "--stop", "-u", type=int)
        for first in (["--until", "1"], ["-u1"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(first + ["--stop=1662500"])
        self.assertEqual(parser.parse_args(["--stop=1"]).until, 1)

    def test_h100_requires_scheduled_job_for_both_launchers(self):
        bench = self.mock("matched_pilot.benchmark")
        for job in (None, "", "0", "-1", " 12", "12a", "1.0", "12\n", "\u0661"):
            with self.subTest(job=job), patch.dict(os.environ):
                if job is None:
                    del os.environ["SLURM_JOB_ID"]
                else:
                    os.environ["SLURM_JOB_ID"] = job
                with self.assertRaises(ValueError):
                    run(self.args(0, 1))
                with self.assertRaises(ValueError):
                    matched_pilot.run(self.pilot_args())
        self.fit.assert_not_called()
        bench.assert_not_called()
        self.assertFalse((self.pack.parent / "result").exists())
        self.device.assert_not_called()

    def test_local_package_and_device_checks_before_fit_or_benchmark(self):
        self.arm = self.pack.parent / "arms/lstm"
        self.arm.parent.mkdir()
        bench = self.mock("matched_pilot.benchmark", return_value={"fit_seconds": 1.})
        args = self.args(0, 1) + ["--architecture=lstm", "--local-lstm"]
        pilot = self.pilot_args("lstm") + ["--local-lstm"]

        def reject():
            with self.assertRaises(ValueError):
                run(args)
            with self.assertRaises(ValueError):
                matched_pilot.run(pilot)
            self.fit.assert_not_called()
            bench.assert_not_called()
            self.assertFalse((self.pack.parent / "result-lstm").exists())

        del os.environ["SLURM_JOB_ID"]
        os.environ["BG_LOCAL_LSTM_GPU"] = self.device.return_value
        self.device.return_value = "example accelerator"
        reject()  # Configured device differs.
        os.environ["BG_LOCAL_LSTM_GPU"] = self.device.return_value
        with patch.dict(os.environ, SLURM_JOB_ID="123"):
            reject()
        with self.assertRaises(ValueError):
            matched_pilot.run(pilot[:-1])
        with self.assertRaises(ValueError):
            matched_pilot.run(self.pilot_args() + ["--local-lstm"])
        native = self.source / "trainers/native.py"
        original = native.read_bytes()
        native.write_bytes(b"tampered")
        reject()
        native.unlink()
        reject()
        native.write_bytes(original)
        extra = self.source / "extra.py"
        extra.write_bytes(b"unlisted")
        reject()
        extra.unlink()
        extra.symlink_to(native)
        reject()
        extra.unlink()
        extra.symlink_to(native.parent, target_is_directory=True)
        reject()
        extra.unlink()
        cache = self.source / "__pycache__/unlisted.pyc"
        cache.parent.mkdir()
        cache.touch()
        reject()
        cache.unlink()
        for filename in ("SHA256SUMS", "INPUT_SHA256"):
            pin = self.pack.parent / filename
            real = pin.rename(pin.with_suffix(".original"))
            pin.symlink_to(real)
            reject()
            pin.unlink()
            real.rename(pin)
        self.assertEqual(run(args)["architecture"], "lstm")
        self.assertEqual(matched_pilot.run(pilot), "lstm")
        self.assertEqual(bench.call_args.args[4], self.package)

    def test_separate_arm_and_wrong_checkpoint(self):
        arms = self.arm.parent / "arms"
        arms.mkdir()
        opt = ["--architecture", "lstm"]
        self.arm = arms / "matched"
        with self.assertRaises(ValueError):
            run(self.args(0, 300) + opt)
        run(self.args(0, 90000))
        self.arm = arms / "lstm"
        with self.assertRaises(ValueError):
            run(self.args(0, 300))
        result = run(self.args(0, 90000) + opt)
        self.assertEqual(result["architecture"], "lstm")
        self.assertEqual(run(self.args(90000, 90011) + opt)["update"], 90011)
        self.fit.reset_mock()
        for name in ("best.pt", "latest.pt"):
            shutil.copyfile(arms / "matched" / name, self.arm / name)
        with self.assertRaises(ValueError):
            run(self.args(90000, 90012) + opt)
        self.fit.assert_not_called()

    def test_pilot_outputs_and_unmasked_sample(self):
        root = self.arm.parent
        data = datasets(read_pack(self.pack, self.digest))
        n = len(DEVELOPMENT) * 16  # one generated visit per cohort
        self.inputs = input_digest(data["train"], data["validation"])
        bench = self.mock("matched_pilot.benchmark", return_value={"fit_seconds": 1.})
        for arm, directory in (("matched", "result"), ("lstm", "result-lstm")):
            flags = [] if arm == "matched" else ["--architecture", "lstm"]
            target = root / directory
            args = self.args(0, 1)[:6] + ["--output", str(target),
                                         "--expected-sample-size", str(n)] + flags
            self.assertEqual(matched_pilot.run(args), arm)
            train, validation, sample, parsed = bench.call_args.args[:4]
            self.assertEqual(parsed.architecture, arm)
            for view in (train, validation, sample):
                self.assertEqual(view.cfg.mask_probability,
                                 0. if arm == "lstm" else Settings().mask_probability)
            self.assertEqual(len(sample), n)
            self.assertEqual(json.loads((target / "timing.json").read_text())["fit_seconds"], 1.)
            with self.assertRaises(FileExistsError):
                matched_pilot.run(args)
        self.assertEqual(data["train"].cfg, Settings())
        self.assertEqual(bench.call_count, 2)

    @patch.dict("os.environ", SLURM_JOB_ID="", BG_LOCAL_LSTM_GPU="example accelerator")
    def test_pilot_rejects_wrong_sample_size_before_benchmark(self):
        root = self.arm.parent
        self.device.return_value = "example accelerator"
        bench = self.mock("matched_pilot.benchmark")
        args = self.args(0, 1)[:6] + ["--output", str(root / "result-lstm"),
                                     "--local-lstm", "--architecture", "lstm"]
        for n in ("0", "1"):
            with self.assertRaises(ValueError):
                matched_pilot.run(args + ["--expected-sample-size", n])
        bench.assert_not_called()

    def test_pilot_checks_plan_identity(self):
        from trainers.native import lstm_windows
        train, val = map(lstm_windows, synthetic(Settings(steps=96), count=32))
        args = SimpleNamespace(architecture="lstm", digest=self.digest, input_digest=self.inputs)
        def wrong_arm(train, validation, plan, directory, **kwargs):
            self.assertEqual(plan, lstm_plan(PLAN))
            self.assertEqual(kwargs["until_update"], 200)
            directory.mkdir()
            config = dict(package_sha256=self.package, plan=asdict(PLAN))
            torch.save(dict(config=config), directory / "latest.pt")
            return None, []
        self.fit.side_effect = wrong_arm
        self.mock("torch.cuda.synchronize")
        with self.assertRaises(ValueError):
            matched_pilot.benchmark(train, val, val, args, self.package, self.arm)
        self.fit.assert_called_once()

    def test_hardware_and_input_guards(self):
        for start, end in ((-1, 1), (0, 0), (0, 1662501), (1, 2)):
            with self.assertRaises(ValueError):
                run(self.args(start, end))
        for count, name in ((2, "NVIDIA H100"), (0, ""), (1, "NVIDIA H200")):
            self.count.return_value, self.device.return_value = count, name
            with self.assertRaises(ValueError):
                run(self.args(0, 1))
        self.count.return_value, self.device.return_value = 1, "NVIDIA H100"
        for idx in (3, 5):
            args = self.args(0, 1)
            args[idx] = "b" * 64
            with self.assertRaises(ValueError):
                run(args)
        self.pack.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run(self.args(0, 1))
        self.fit.assert_not_called()

    def test_resume_rejects_changed_identity_and_history(self):
        run(self.args(0, 90011))
        self.fit.reset_mock()
        for args in (self.args(0, 10), self.args(90010, 90020)):
            with self.assertRaises(ValueError):
                run(args)
        path = self.arm / "latest.pt"
        original = path.read_bytes()
        for key, value in (("objective", "point-reconstruction-alarms-v1"),
                           ("package_sha256", "b" * 64), ("plan", asdict(PLAN))):
            state = torch.load(path, weights_only=True)
            state["config"][key] = value
            torch.save(state, path)
            with self.assertRaises(ValueError):
                run(self.args(90011, 90020))
            path.write_bytes(original)
        with patch("trainers.native._package_identity", return_value=None), self.assertRaises(ValueError):
            run(self.args(90011, 90020))
        (self.arm.parent / "SHA256SUMS").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run(self.args(90011, 90020))
        self.fit.assert_not_called()


class CPUHistoryTests(unittest.TestCase):
    def test_real_checkpoint_history(self):
        train, val = synthetic(Settings(steps=48), count=16)
        plan = replace(PLAN, architecture="matched", mode="none", batch_size=4,
                       batches_per_epoch=3, epochs=2, lr_interval=2, token_size=16, encoder_layers=1)
        with TemporaryDirectory() as tmp, patch("trainers.native._package_identity", return_value="a"*64):
            path = Path(tmp) / "arm"
            config = dict(plan=asdict(plan), objective="point-only-v1", package_sha256="a"*64)
            for i, update in enumerate((2, 3, 4)):
                _, history = fit(train, val, plan, path, digest="generated", expected={"Ohio"},
                                 device="cpu", until_update=update, resume=bool(i))
                saved = matched_history(path, plan, update, config, {"Ohio"}, final=True)
                self.assertEqual(saved, history)
                self.assertEqual(json.loads(json.dumps(saved, allow_nan=False)), saved)
            self.assertIsNone(saved[-1]["alarm_bce"])
            self.assertIsNone(json.loads((path / "progress.json").read_text())["validation"]["alarm_bce"])
            for key, value in (("alarm_bce", [1., 2.]), ("rmse", [None, 1., 2.])):
                with patch("train_matched.checkpoint", return_value=[dict(saved[-1], **{key: value})]):
                    with self.assertRaises(ValueError):
                        matched_history(path, plan, update, config, {"Ohio"}, final=True)
