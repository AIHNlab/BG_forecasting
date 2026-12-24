"""Generated inputs, mocked H100 CLI, and a real small CPU checkpoint."""
from copy import copy
from dataclasses import asdict, replace
from hashlib import sha256
from contextlib import redirect_stderr
from io import StringIO
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


from data.windows import Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.native import fit
from trainers.native_pilot import PLAN, synthetic
from trainers.native_run import Selection, input_digest
from train_control import control_history, control_plan, run


class ControlCLITests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.arm, self.pack = root / "arms/full-on-s43", root / "data.npz"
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
        self.root = root
        self.arm.parent.mkdir()
        self.source = root / "source/train_control.py"
        self.source.parent.mkdir()
        self.source.write_bytes(b"generated")
        manifest = f"{sha256(b'generated').hexdigest()}  source/train_control.py\n".encode()
        (root / "SHA256SUMS").write_bytes(manifest)
        self.package = sha256(manifest).hexdigest()
        self.mock("train_control.__file__", new=str(root / "source/train_control.py"))
        self.mock("trainers.native.__file__", new=str(root / "source/trainers/native.py"))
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

    def args(self, start, until, mode="full", alarms="on", seed=43):
        return ["--pack", str(self.pack), "--digest", self.digest, "--input-digest", self.inputs,
                "--output", str(self.arm), "--start", str(start), "--until", str(until),
                "--mode", mode, "--alarms", alarms, "--seed", str(seed)]

    def save(self, train, val, plan, path, **kw):
        mode, alarms, seed, *suffix = path.name.split("-")
        self.assertEqual(plan, replace(PLAN, mode=mode, optimize_alarms=alarms == "on",
                                       seed=int(seed[1:]), ablation=suffix[0] if suffix else "none"))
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
                      package_sha256=self.package, objective=plan.objective,
                      torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                      device="cuda:0", gpu=self.device.return_value, cuda=torch.version.cuda)
        update = kw["until_update"]
        steps = list(range(plan.batches_per_epoch, update + 1, plan.batches_per_epoch))
        if update == plan.cycle_updates:
            steps.append(update)
        model = {"weight": torch.ones(2)}
        selection, history, best = Selection(), [], None
        for step in steps:
            cycle = step == plan.cycle_updates
            row = dict(update=step, cycle_end=cycle, score=1., rmse=[1.]*3,
                       alarm_bce=[1., 2.] if plan.optimize_alarms else None,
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
            self.assertEqual(result, dict(architecture="native", mode="full", alarms="on",
                                          seed=43, ablation="none", start=start, update=until, validations=checks,
                                          train_windows=288, validation_windows=288))

    def test_control_grid(self):
        self.device.return_value = "NVIDIA GeForce RTX 4090"
        for mode in ("full", "cgm", "none"):
            for alarms in ("on", "off"):
                for seed in (42, 43, 44):
                    self.arm = self.arm.parent / f"{mode}-{alarms}-s{seed}"
                    if self.arm.name in ("full-on-s42", "cgm-on-s42"):
                        for suffix in ([], ["--ablation", "none"]):
                            with self.assertRaises(ValueError):
                                run(self.args(0, 83129, mode, alarms, seed) + suffix)
                        continue
                    result = run(self.args(0, 83129, mode, alarms, seed))
                    self.assertEqual(result["validations"], 1)
        self.assertEqual(self.fit.call_count, 16)

    @patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}, clear=True)
    def test_local_pair_resume_and_device_identity(self):
        local = "NVIDIA GeForce RTX 2060 SUPER"
        for mode in ("full", "cgm"):
            self.arm = self.root / "arms" / f"{mode}-on-s44"
            self.device.return_value = local
            run(self.args(0, 83129, mode, seed=44) + ["--local-pair"])
            result = run(self.args(83129, 166258, mode, seed=44) + ["--local-pair", "--ablation=none"])
            self.assertEqual(result, dict(architecture="native", mode=mode, alarms="on", seed=44,
                                          ablation="none", start=83129, update=166258, validations=2,
                                          train_windows=288, validation_windows=288))
            self.assertEqual(self.fit.call_count, 2)
            self.fit.reset_mock()
            self.device.return_value = "NVIDIA H100 80GB HBM3"
            with self.assertRaises(ValueError):
                run(self.args(166258, 166259, mode, seed=44))
            self.fit.assert_not_called()

    @patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}, clear=True)
    def test_local_pair_requires_opt_in_exact_device_and_local_environment(self):
        self.arm = self.root / "arms/full-on-s44"
        args = self.args(0, 83129, seed=44)
        local = "NVIDIA GeForce RTX 2060 SUPER"
        self.device.return_value = local
        with self.assertRaises(ValueError):
            run(args)
        for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURMD_NODENAME", "SBATCH_ACCOUNT", "SRUN_DEBUG"):
            with self.subTest(key=key), patch.dict("os.environ", {key: "1"}), self.assertRaises(ValueError):
                run(args + ["--local-pair"])
        for count, name in ((0, local), (2, local), (1, local + " "), (1, "NVIDIA GeForce RTX 2060"),
                            (1, "NVIDIA GeForce RTX 4090"), (1, "NVIDIA H100 80GB HBM3")):
            self.count.return_value, self.device.return_value = count, name
            with self.subTest(count=count, name=name), self.assertRaises(ValueError):
                run(args + ["--local-pair"])
        self.fit.assert_not_called()
        run(args)
        self.fit.reset_mock()
        self.device.return_value = local
        with self.assertRaises(ValueError):
            run(self.args(83129, 83130, seed=44) + ["--local-pair"])
        self.fit.assert_not_called()

    @patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}, clear=True)
    def test_local_pair_rejects_other_arms_and_malformed_options(self):
        self.device.return_value = "NVIDIA GeForce RTX 2060 SUPER"
        for mode, alarms, seed, suffix in (("full", "on", 43, ""), ("cgm", "on", 42, ""),
                                           ("none", "on", 44, ""), ("cgm", "off", 44, ""),
                                           ("full", "on", 44, "-no_metadata")):
            self.arm = self.root / "arms" / f"{mode}-{alarms}-s{seed}{suffix}"
            flags = ["--ablation", suffix[1:]] if suffix else []
            with self.subTest(arm=self.arm.name), self.assertRaises(ValueError):
                run(self.args(0, 1, mode, alarms, seed) + flags + ["--local-pair"])
        self.arm = self.root / "arms/full-on-s44"
        for flags in (["--local-p"], ["--local-pair="], ["--local-pair=1"], ["--local-pair", "false"],
                      ["--local-pair", "--local-pair"], ["--seed=44", "--local-pair"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run(self.args(0, 1, seed=44) + flags)
        self.fit.assert_not_called()

    def test_ablation_identity_and_resume(self):
        from trainers.native import _ABLATIONS
        run(self.args(0, 1) + ["--ablation", "none"])
        run(self.args(1, 2))
        for arm in sorted(_ABLATIONS - {"none"}):
            mode, alarms = ("none", "off") if arm == "no_recorded_events" else ("full", "on")
            self.arm = self.arm.parent / f"{mode}-{alarms}-s42-{arm}"
            flags = ["--ablation", arm]
            result = run(self.args(0, 90000, mode, alarms, 42) + flags)
            self.assertEqual(result["ablation"], arm)
            run(self.args(90000, 90001, mode, alarms, 42) + flags)
            self.fit.reset_mock()
            latest = self.arm / "latest.pt"
            state = torch.load(latest, weights_only=True)
            state["config"]["plan"]["ablation"] = "none"
            torch.save(state, latest)
            with self.assertRaises(ValueError):
                run(self.args(90001, 90002, mode, alarms, 42) + flags)
            self.fit.assert_not_called()

    def test_malformed_or_aliased_ablation(self):
        for flags in (["--ablation"], ["--ablation", ""], ["--ablation", "../no_metadata"],
                      ["--abl", "none"], ["--ablation=context_1d", "--ablation", "none"],
                      ["--mode=full"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run(self.args(0, 1) + flags)
        with self.assertRaises(ValueError):
            run(self.args(0, 1) + ["--ablation", "context_1d"])
        self.arm = self.arm.parent / "full-on-s43-context_1d"
        for flags in ([], ["--ablation", "no_metadata"]):
            with self.assertRaises(ValueError):
                run(self.args(0, 1) + flags)
        self.fit.assert_not_called()

    def test_paths_source_and_options(self):
        for options in (("bad", "on", 42), ("full", "x", 42), ("none", "off", 45)):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run(self.args(0, 10, *options))
        for options in (("none", "on", 42), ("full", "off", 42), ("full", "on", 44)):
            with self.assertRaises(ValueError):
                run(self.args(0, 10, *options))
        extra = self.source.parent / "extra.py"
        extra.touch()
        with self.assertRaises(ValueError):
            run(self.args(0, 1))
        extra.unlink()
        self.source.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            run(self.args(0, 1))
        self.fit.assert_not_called()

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
        for key, value in (("objective", "point-reconstruction-no-alarms-v1"),
                           ("package_sha256", "b" * 64), ("plan", asdict(replace(PLAN, seed=44)))):
            state = torch.load(path, weights_only=True)
            state["config"][key] = value
            torch.save(state, path)
            with self.assertRaises(ValueError):
                run(self.args(90011, 90020))
            path.write_bytes(original)
        with patch("trainers.native._package_identity", return_value=None), self.assertRaises(ValueError):
            run(self.args(90011, 90020))
        (self.root / "SHA256SUMS").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run(self.args(90011, 90020))
        self.fit.assert_not_called()

    def test_mismatched_selected_weights_or_alarm_history(self):
        run(self.args(0, 90000))
        self.fit.reset_mock()
        best = self.arm / "best.pt"
        saved = best.read_bytes()
        state = torch.load(best, weights_only=True)
        state["model"]["weight"].zero_()
        torch.save(state, best)
        with self.assertRaises(ValueError):
            run(self.args(90000, 90001))
        best.write_bytes(saved)
        latest = self.arm / "latest.pt"
        state = torch.load(latest, weights_only=True)
        state["history"][0]["alarm_bce"] = None
        torch.save(state, latest)
        torch.save(state["best"], best)
        with self.assertRaises(ValueError):
            run(self.args(90000, 90001))
        self.fit.assert_not_called()


class CPUParityTests(unittest.TestCase):
    def test_native_default_objective_parity(self):
        train, val = synthetic(Settings(steps=48, mask_probability=.6), count=16)
        with TemporaryDirectory() as tmp:
            results = []
            for i, base in enumerate((PLAN, control_plan("full", "on", 42),
                                      control_plan("none", "off", 43))):
                plan = replace(base, batch_size=4, batches_per_epoch=3, epochs=2,
                               lr_interval=2, token_size=16, encoder_layers=1)
                path = Path(tmp) / str(i)
                _, history = fit(train, val, plan, path, digest="generated", expected={"Ohio"},
                                 device="cpu", until_update=3)
                config = dict(plan=asdict(plan), objective=plan.objective)
                saved = control_history(path, plan, 3, config, {"Ohio"}, final=True)
                self.assertEqual(saved, history)
                self.assertEqual(saved[0]["alarm_bce"] is not None, i != 2)
                results.append(torch.load(path / "latest.pt", weights_only=True))
            first, second = results[:2]
            self.assertEqual(first["history"], second["history"])
            for name, tensor in first["model"].items():
                self.assertTrue(torch.equal(tensor, second["model"][name]), name)
