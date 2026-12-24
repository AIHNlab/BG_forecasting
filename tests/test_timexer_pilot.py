"""Generated fixtures, one tiny CPU fit, and an offline batch-script mock."""
from contextlib import redirect_stderr
from copy import copy, deepcopy
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import timexer_pilot as pilot
from data.windows import Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers import native
from trainers.development_timing import timing_validation
from trainers.native_pilot import PLAN, read_state, synthetic
from trainers.native_run import input_digest, random_state, restore_random


def timings(n):
    return dict(warmup_batches=100, timed_batches=100, validation_windows=n, fit_seconds=5.,
                warmup_seconds=2., block_seconds=1., loader_seconds=.1, first_write_s=.1,
                validation_seconds=2., validation_windows_s=n / 2., checkpoint_bytes=40,
                peak_rss_mib=10., peak_allocated_mib=1., peak_reserved_mib=2.)


class StateTests(unittest.TestCase):
    def test_real_cpu_fit_and_corruption(self):
        self.addCleanup(restore_random, random_state())
        train, validation = synthetic(Settings(steps=48), count=7)
        plan = native.timexer_plan(replace(PLAN, batch_size=2, token_size=8, encoder_layers=1))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit"
            result = native.fit(train, validation, plan, path, digest="synthetic", expected={"Ohio"},
                                device="cpu", until_update=200, checkpoint_every=100)
            self.assertEqual(result, (None, []))
            state = read_state(path)
        config = deepcopy(state["config"])
        model = native.build(train, plan)
        for row in state["performance"]:
            row.update(peak_allocated_mib=1., peak_reserved_mib=2.)  # CPU fixture
        warm, timed = pilot.check_state(state, config, plan, model)
        self.assertEqual([warm["update"], timed["update"]], [100, 200])
        report = native.evaluate(model, validation, 2, expected={"Ohio"})
        pilot.check_validation(report, validation, {"Ohio"})
        self.assertEqual(report["cohorts"]["Ohio"]["windows"], [7] * 3)
        for key, value in (("windows", [6] * 3), ("rmse", [1., float("inf"), 1.])):
            with patch.dict(report["cohorts"]["Ohio"], {key: value}), self.assertRaises(ValueError):
                pilot.check_validation(report, validation, {"Ohio"})
        for mutate in (
            lambda s: s.update(draws=399),
            lambda s: s.update(status="complete"),
            lambda s: s["config"]["plan"].update(architecture="matched"),
            lambda s: s["scheduler"].update(last_epoch=1),
            lambda s: s["scheduler"].update(gamma=float("inf")),
            lambda s: s["optimizer"]["param_groups"][1].update(eps=float("nan")),
            lambda s: s["performance"][0].update(loss=float("nan")),
            lambda s: s["performance"][1]["components"].update(hyper=0.),
            lambda s: s["performance"][1].update(peak_reserved_mib=0.),
            lambda s: next(iter(s["model"].values())).fill_(float("inf")),
            lambda s: s["optimizer"]["param_groups"][1].update(weight_decay=1.),
            lambda s: s["optimizer"]["param_groups"][0]["params"].pop(),
            lambda s: s["optimizer"]["state"].pop(0),
            lambda s: s["optimizer"]["state"][0]["step"].fill_(199),
            lambda s: s["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
            lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1.),
        ):
            bad = deepcopy(state)
            mutate(bad)
            with self.assertRaises(ValueError):
                pilot.check_state(bad, config, plan, model)

    def test_fixed_fit_bounds_and_full_input_pair(self):
        train, validation = synthetic(count=20)
        sample = timing_validation(validation)
        args = SimpleNamespace(input_digest="b"*64, digest="a"*64, package_sha256="c"*64)
        with patch("torch.backends.cuda", SimpleNamespace(matmul=SimpleNamespace())), \
             patch("torch.backends.cudnn", SimpleNamespace()), \
             patch("torch.cuda.get_device_name", return_value="H100"), \
             patch.object(native, "fit", side_effect=RuntimeError("stop")) as fit:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                pilot.benchmark(train, validation, sample, args, Path("unused"))
            fit.assert_called_once_with(train, validation, native.timexer_plan(PLAN), Path("unused"),
                                        digest=args.digest, expected=DEVELOPMENT, device="cuda:0",
                                        until_update=200, checkpoint_every=100, resume=False)

    def test_release_is_timings_only(self):
        values = dict(preparation_seconds=1., **timings(7))
        pilot.check_timing(values, 7)
        for key, value in (("score", 0.), ("block_seconds", 0.), ("peak_reserved_mib", .5),
                           ("loader_seconds", 2.), ("first_write_s", True), ("warmup_batches", 99),
                           ("timed_batches", 101), ("validation_windows", 8),
                           ("validation_windows_s", 7.), ("fit_seconds", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot.check_timing(dict(values, **{key: value}), 7)


def manifest(root):
    files = sorted(p for p in (root / "source").rglob("*") if p.is_file())
    payload = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in files)
    (root / "SHA256SUMS").write_text(payload)
    return sha256(payload.encode()).hexdigest()


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        root = self.root = base / "attempt"
        root.mkdir(mode=0o700)
        self.scratch = base / "timexer-pilot.ABCDE12345"
        self.scratch.mkdir(mode=0o700)
        self.pack = base / "synthetic.npz"
        self.output = root / "result-timexer"
        self.digest = "d"*64
        blocks = {}
        for view in synthetic(count=20):
            group = []
            for name in sorted(DEVELOPMENT):
                series = copy(view.series[0])
                series.record = replace(series.record, dataset="Ohio2018" if name == "Ohio" else name)
                series.cohort, series.cadence = name, series.record.cadence // 5
                group.append(series)
            blocks[view.partition] = group
        write_pack(blocks, self.digest, self.pack)
        data = datasets(read_pack(self.pack, self.digest))
        self.inputs = input_digest(data["train"], data["validation"])
        (root / "INPUT_SHA256").write_text(sha256(self.pack.read_bytes()).hexdigest())
        self.source = root / "source"
        for module in ("timexer_pilot", "trainers.native", "architectures.timexer"):
            path = self.source / (module.replace(".", "/") + ".py")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(module.encode())
            self.mock(module + ".__file__", new=str(path))
        package = manifest(root)
        self.n = 16 * len(DEVELOPMENT)
        self.args = ["--architecture", "timexer", "--pack", str(self.pack), "--digest", self.digest,
                     "--input-digest", self.inputs, "--expected-sample-size", str(self.n),
                     "--package-sha256", package, "--output", str(self.output)]
        env = patch.dict(os.environ, SLURM_JOB_ID="55", SLURM_SUBMIT_DIR=str(root),
                         SLURM_JOB_ACCOUNT="gratis", SLURM_JOB_QOS="job_gratis",
                         SLURM_JOB_PARTITION="gpu", SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1",
                         SLURM_CPUS_PER_TASK="2", SLURM_MEM_PER_NODE="16384", SLURM_GPUS_ON_NODE="1",
                         SLURM_TMPDIR=str(base), TMPDIR=str(self.scratch),
                         SLURM_ARRAY_JOB_ID="", SLURM_ARRAY_TASK_ID="", SLURM_RESTART_COUNT="0")
        self.addCleanup(env.stop)
        env.start()
        self.mock("torch.cuda.is_available", return_value=True)
        self.count = self.mock("torch.cuda.device_count", return_value=1)
        self.gpu = self.mock("torch.cuda.get_device_name", return_value="NVIDIA H100 80GB HBM3")
        self.benchmark = self.mock("timexer_pilot.benchmark", return_value=timings(self.n))

    def mock(self, name, **kwargs):
        p = patch(name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def test_full_development_identity_sample_and_single_use(self):
        pilot.run(self.args)
        train, validation, sample, _, work = self.benchmark.call_args.args
        self.assertEqual(input_digest(train, validation), self.inputs)
        self.assertTrue(train.augment and not validation.augment)
        self.assertEqual(train.cfg, Settings())
        self.assertEqual(input_digest(sample), input_digest(timing_validation(validation)))
        self.assertEqual(len(sample), self.n)
        self.assertTrue(work.is_relative_to(self.scratch))
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(list(self.output.iterdir()), [self.output / "timing.json"])
        result = json.loads((self.output / "timing.json").read_text())
        self.assertGreater(result.pop("preparation_seconds"), 0.)
        self.assertEqual(result, timings(self.n))
        with self.assertRaises(FileExistsError):
            pilot.run(self.args)
        self.benchmark.assert_called_once()

    def test_opt_in_hardware_and_paths(self):
        for argv in (self.args[2:], ["--architecture=matched"] + self.args[2:],
                     self.args + ["--architecture=timexer"], self.args + ["--local-lstm"],
                     self.args + ["--expected-sample-size=1"], self.args + ["--until=250"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                pilot.run(argv)
        for key, value in (("SLURM_JOB_ID", "0"), ("SLURM_JOB_ID", ""), ("SLURM_JOB_ID", "1\n"),
                           ("SLURM_ARRAY_JOB_ID", "9"), ("SLURM_RESTART_COUNT", "1"),
                           ("SLURM_JOB_ACCOUNT", "other"), ("SLURM_JOB_QOS", "other"),
                           ("SLURM_JOB_PARTITION", "other"), ("SLURM_CPUS_PER_TASK", "4"),
                           ("SLURM_SUBMIT_DIR", "."), ("TMPDIR", str(self.root))):
            with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                pilot.run(self.args)
        for n, gpu in ((0, ""), (2, "H100"), (1, "H1000"), (1, "A100")):
            self.count.return_value, self.gpu.return_value = n, gpu
            with self.assertRaises(ValueError):
                pilot.run(self.args)
        self.count.return_value, self.gpu.return_value = 1, "H100"
        alias = self.root / "alias"
        alias.symlink_to(self.pack)
        for index, value in ((3, str(alias)), (3, "relative"), (13, str(self.root / "result"))):
            args = self.args.copy()
            args[index] = value
            with self.assertRaises(ValueError):
                pilot.run(args)
        self.assertFalse(self.output.exists())
        self.benchmark.assert_not_called()

    def test_reject_bad_pins_and_sample_before_fit(self):
        for index, value in ((11, "a"*64), (5, "a"*64), (7, "a"*64), (9, "01"), (9, "143")):
            args = self.args.copy()
            args[index] = value
            with self.assertRaises(ValueError):
                pilot.run(args)
            if self.output.exists():
                self.output.rmdir()
        self.pack.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            pilot.run(self.args)
        self.output.rmdir()
        (self.source / "architectures/timexer.py").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            pilot.run(self.args)
        self.assertFalse(self.output.exists())
        self.benchmark.assert_not_called()

    def test_failed_fit_keeps_no_artifacts(self):
        def fail(*args):
            work = args[-1]
            work.mkdir()
            (work / "latest.pt").write_bytes(b"synthetic")
            raise RuntimeError("simulated failure")

        self.benchmark.side_effect = fail
        with self.assertRaises(RuntimeError):
            pilot.run(self.args)
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(list(self.scratch.iterdir()), [])


class BatchScriptTests(unittest.TestCase):
    def test_offline_mock(self):
        script = Path(pilot.__file__).with_name("timexer-pilot.sbatch")
        subprocess.run(["/bin/bash", "-n", script], check=True)
        text = script.read_text()
        for directive in ("account=gratis", "partition=gpu", "qos=job_gratis", "gres=gpu:h100:1",
                          "nodes=1", "ntasks=1", "cpus-per-task=2", "mem=16G", "time=00:10:00",
                          "no-requeue"):
            self.assertIn("#SBATCH --" + directive, text.splitlines())
        self.assertNotIn("#SBATCH --array", text)
        step = "srun --ntasks=1 --kill-on-bad-exit=1 "
        self.assertIn(step + "timeout --kill-after=20s 510s", text)
        driver = text.replace(step, "")
        self.assertNotRegex(driver, r"\b(srun|sbatch|salloc|scancel|ssh)\b")

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        scratch = base / "scratch"
        scratch.mkdir()
        root = base / "attempt"
        root.mkdir(mode=0o700)
        source = root / "source"
        (source / "architectures").mkdir(parents=True)
        (source / "architectures/timexer.py").touch()
        (root / "driver").write_text(driver)
        (root / "pack").write_bytes(b"synthetic")
        (root / "INPUT_SHA256").write_text(sha256(b"synthetic").hexdigest())
        # Use the real readback checker but replace the entry point completely.
        checks, sep, _ = Path(pilot.__file__).read_text().partition('if __name__ == "__main__":')
        self.assertTrue(sep)
        stub = '''
if __name__ == "__main__":
    print("PRIVATE_SENTINEL")
    print("PRIVATE_SENTINEL", file=sys.stderr)
    root = Path.cwd().parent
    assert len(sys.argv) == 15
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    assert args == {"--architecture": "timexer", "--pack": str(root / "pack"),
                    "--digest": "a"*64, "--input-digest": "b"*64, "--expected-sample-size": "7",
                    "--output": str(root / "result-timexer"),
                    "--package-sha256": sha256((root / "SHA256SUMS").read_bytes()).hexdigest()}
    assert os.environ["PYTHONHASHSEED"] == "42" and os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert Path(os.environ["TMPDIR"]).parent == Path(os.environ["SLURM_TMPDIR"])
    (root / "called").touch()
    mode = os.environ["CASE"]
    if mode == "fail":
        raise ValueError("PRIVATE_SENTINEL")
    output = Path(args["--output"])
    output.mkdir()
    if mode == "extra":
        (output / "latest.pt").touch()
    if mode == "score":
        payload["score"] = 0.
    (output / "timing.json").write_text(json.dumps(payload))
'''
        good = dict(preparation_seconds=1., **timings(7))
        (source / "timexer_pilot.py").write_text(checks + f"payload = {good!r}\n" + stub)
        package = manifest(root)
        args = [sys.executable, str(root / "pack"), "a"*64, "b"*64, "7", package]
        env = dict(PATH="/usr/bin:/bin", SLURM_JOB_ID="55", SLURM_JOB_ACCOUNT="gratis",
                   SLURM_JOB_PARTITION="gpu", SLURM_JOB_QOS="job_gratis", SLURM_JOB_NUM_NODES="1",
                   SLURM_NTASKS="1", SLURM_CPUS_PER_TASK="2", SLURM_MEM_PER_NODE="16384",
                   SLURM_GPUS_ON_NODE="1", SLURM_SUBMIT_DIR=str(root), SLURM_TMPDIR=str(scratch),
                   CUDA_VISIBLE_DEVICES="", CASE="ok")

        def run(expected, *argv, **overrides):
            result = subprocess.run(["/bin/bash", "driver", *argv], cwd=root,
                                    env=dict(env, **overrides), text=True, capture_output=True,
                                    timeout=20)
            self.assertEqual(result.returncode == 0, expected == "complete", result.stdout)
            self.assertEqual(result.stderr, "")
            self.assertEqual(result.stdout, f"TimeXer pilot {expected}\n")
            self.assertEqual(list(scratch.iterdir()), [])

        for key, value in (("SLURM_JOB_ID", "0"), ("SLURM_ARRAY_TASK_ID", "1"),
                           ("SLURM_RESTART_COUNT", "1"), ("SLURM_JOB_ACCOUNT", "other"),
                           ("SLURM_GPUS_ON_NODE", "2"), ("SLURM_MEM_PER_NODE", "32768")):
            run("failed during preflight", *args, **{key: value})
        run("failed during preflight", *args, "extra")
        run("failed during integrity", *args[:-1], "c"*64)
        link = source / "extra"
        link.symlink_to(root / "pack")
        run("failed during integrity", *args)
        link.unlink()
        self.assertFalse((root / "called").exists())
        run("failed during benchmark", *args, CASE="fail")
        self.assertTrue((root / "called").exists())
        for mode in ("score", "extra"):
            run("failed during verification", *args, CASE=mode)
            (root / "result-timexer").rename(root / mode)
        run("complete", *args)
        run("failed during preflight", *args)
