"""Generated CPU states only. No allocation or device queries."""
from contextlib import redirect_stderr
from dataclasses import asdict, replace
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import train_timexer as tx
from data.windows import Settings
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import write_pack, read_pack
from trainers import native
from trainers.native_pilot import PLAN, synthetic, read_state
from trainers.native_run import input_digest, random_state, restore_random
from trainers.stage_c import verify_source

SMALL = native.timexer_plan(replace(PLAN, token_size=16, encoder_layers=1, epochs=10,
                                    batch_size=3, batches_per_epoch=2, lr_interval=1))


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        root = self.root = base / "attempt"
        (root / "arms/.timexer.lock").mkdir(parents=True)
        source = root / "source"
        (source / "architectures").mkdir(parents=True)
        entry = source / "train_timexer.py"
        entry.write_text("synthetic")
        model = source / "architectures/timexer.py"
        model.touch()
        trainer = source / "trainers/native.py"
        trainer.parent.mkdir()
        trainer.touch()
        manifest = root / "SHA256SUMS"
        files = (entry, model, trainer)
        manifest.write_text("".join(f"{pin(p)}  {p.relative_to(root)}\n" for p in files))
        pack = base / "pack"
        pack.write_bytes(b"synthetic")
        (root / "INPUT_SHA256").write_text(pin(pack))
        scratch = base / "timexer.ABCDE12345"
        scratch.mkdir()
        self.argv = ["--pack", str(pack), "--output", str(root / "arms/timexer"),
                     "--digest", "a"*64, "--input-digest", "b"*64, "--package-sha256",
                     pin(manifest), "--pack-sha256", pin(pack), "--start", "0", "--until", "10",
                     "--architecture", "timexer"]
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(source)
        env = patch.dict(os.environ, clear=True, SLURM_SUBMIT_DIR=str(root), SLURM_JOB_ID="73",
                         SLURM_JOB_ACCOUNT="gratis", SLURM_JOB_QOS="job_gratis",
                         SLURM_JOB_PARTITION="gpu", SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1",
                         SLURM_CPUS_PER_TASK="2", SLURM_MEM_PER_NODE="16384", SLURM_GPUS_ON_NODE="1",
                         SLURM_JOB_GPUS="3", SLURM_TMPDIR=str(base), TMPDIR=str(scratch),
                         CUDA_VISIBLE_DEVICES="0")
        env.start()
        self.addCleanup(env.stop)
        self.mock("train_timexer.__file__", new=str(entry))
        self.mock("trainers.native.__file__", new=str(trainer))
        self.mock("torch.cuda.is_available", return_value=True)
        self.count = self.mock("torch.cuda.device_count", return_value=1)
        self.gpu = self.mock("torch.cuda.get_device_name", return_value="NVIDIA H100 80GB HBM3")
        self.mock("torch.backends.cuda", new=SimpleNamespace(matmul=SimpleNamespace()))
        self.mock("torch.backends.cudnn", new=SimpleNamespace())
        self.development = self.mock("train_timexer._development", side_effect=RuntimeError("launch accepted"))

    def mock(self, name, **kwargs):
        context = patch(name, **kwargs)
        self.addCleanup(context.stop)
        return context.start()

    def test_local_requires_opt_in_and_isolated_device(self):
        local = self.argv + ["--local-timexer"]
        self.gpu.return_value = "NVIDIA GeForce RTX 2060 SUPER"
        with self.assertRaises(ValueError):
            tx.run(local)
        with patch.dict(os.environ, clear=True, CUDA_VISIBLE_DEVICES="0", TMPDIR=os.environ["TMPDIR"]):
            with self.assertRaises(ValueError):
                tx.run(self.argv)
            for key, value in (("SLURM_JOB_ID", ""), ("SLURMD_NODENAME", "node"),
                               ("SBATCH_QOS", "x"), ("SRUN_CPUS_PER_TASK", "1"),
                               ("SALLOC_ACCOUNT", "x"), ("CUDA_VISIBLE_DEVICES", "0,1"),
                               ("CUDA_VISIBLE_DEVICES", "1"), ("TMPDIR", str(self.root))):
                with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                    tx.run(local)
            for count, name in ((0, ""), (2, self.gpu.return_value), (1, "NVIDIA H100")):
                with patch("torch.cuda.device_count", return_value=count), \
                     patch("torch.cuda.get_device_name", return_value=name), self.assertRaises(ValueError):
                    tx.run(local)
            for flag in ("--pack-sha256", "--package-sha256"):
                wrong = local.copy()
                wrong[wrong.index(flag) + 1] = "0" * 64
                with self.assertRaises(ValueError):
                    tx.run(wrong)
            self.development.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "launch accepted"):
                tx.run(local)
            self.development.assert_called_once()
            (self.root / "source/architectures/timexer.py").write_text("changed")
            with self.assertRaises(ValueError):
                tx.run(local)
            self.development.assert_called_once()

    def test_effective_allocation_and_paths_before_data(self):
        for key, value in (("SLURM_JOB_ID", "0"), ("SLURM_ARRAY_JOB_ID", "8"),
                           ("SLURM_ARRAY_TASK_ID", "0"), ("SLURM_RESTART_COUNT", "1"),
                           ("SLURM_JOB_ACCOUNT", "other"), ("SLURM_JOB_QOS", "other"),
                           ("SLURM_JOB_PARTITION", "other"), ("SLURM_JOB_NUM_NODES", "2"),
                           ("SLURM_NTASKS", "2"), ("SLURM_CPUS_PER_TASK", "4"),
                           ("SLURM_MEM_PER_NODE", "32768"), ("SLURM_GPUS_ON_NODE", "2"),
                           ("SLURM_JOB_GPUS", "2,3"), ("SLURM_STEP_GPUS", "0,1"),
                           ("CUDA_VISIBLE_DEVICES", "0,1"), ("CUDA_VISIBLE_DEVICES", ""),
                           ("SLURM_SUBMIT_DIR", str(self.root.parent)), ("TMPDIR", str(self.root))):
            with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                tx.run(self.argv)
        with patch.object(Path, "cwd", return_value=self.root), self.assertRaises(ValueError):
            tx.run(self.argv)
        for count, gpu in ((0, ""), (2, "H100"), (1, "A100")):
            self.count.return_value, self.gpu.return_value = count, gpu
            with self.assertRaises(ValueError):
                tx.run(self.argv)
        self.development.assert_not_called()
        self.count.return_value, self.gpu.return_value = 1, "NVIDIA H100"
        with self.assertRaisesRegex(RuntimeError, "launch accepted"):
            tx.run(self.argv)
        self.development.assert_called_once()
        self.assertFalse((self.root / "arms/timexer").exists())


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        self.addCleanup(restore_random, random_state())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.arms = self.root / "arms"
        self.arms.mkdir(mode=0o700)
        (self.arms / ".timexer.lock").mkdir(mode=0o700)
        self.train, self.val = synthetic(Settings(steps=72, mask_probability=.3), count=7)
        self.a = SimpleNamespace(output=self.arms / "timexer", start=0, until=3, resume_sha256=None,
                                 package_sha256="a"*64, digest="b"*64,
                                 input_digest=input_digest(self.train, self.val))
        context = patch.object(native, "_package_identity", return_value=self.a.package_sha256)
        context.start()
        self.addCleanup(context.stop)

    def execute(self):
        with tx._reservation(self.root, self.a):
            result = tx._segment(self.a, self.train, self.val, SMALL, {"Ohio"}, device="cpu")
        self.assertEqual(result["snapshot_sha256"], tx._snapshot(self.a.output))
        return result

    def pause(self):
        report = self.execute()
        self.a.start, self.a.until = 3, 4
        self.a.resume_sha256 = report["snapshot_sha256"]
        return read_state(self.a.output)

    def test_bounds_and_explicit_options(self):
        pack = self.root / "dummy"
        pack.touch()
        argv = ["--pack", str(pack), "--output", str(self.a.output), "--digest", "1"*64,
                "--input-digest", "2"*64, "--package-sha256", "3"*64, "--pack-sha256", "4"*64,
                "--start", "0", "--until", "1662500", "--architecture", "timexer"]
        a = tx._args(argv)
        plan = native.timexer_plan(PLAN)
        self.assertEqual((plan.seed, plan.batches_per_epoch, plan.cycle_updates), (42, 83129, a.until))
        self.assertEqual(a.until // plan.batches_per_epoch + 1, 20)
        for bad in (argv[:-2], argv[:-1]+["matched"], argv+["--until=10"],
                    argv+["--resume-sha256", "5"*64], argv+["--local-lstm"]):
            with redirect_stderr(StringIO()), self.assertRaises((ValueError, SystemExit)):
                tx._args(bad)
        for key, value in (("--start", "1"), ("--start", "00"), ("--until", "1662501"),
                           ("--until", "0"), ("--package-sha256", "f"*63)):
            bad = list(argv)
            bad[bad.index(key)+1] = value
            with redirect_stderr(StringIO()), self.assertRaises((ValueError, SystemExit)):
                tx._args(bad)
        argv[argv.index("--start")+1] = "83129"
        self.assertEqual(tx._args(argv+["--resume-sha256", "e"*64]).start, 83129)

    def test_first_cycle_selection_and_schedule(self):
        from train_development import validate_history
        from trainers.native_run import Selection

        plan = native.timexer_plan(PLAN)
        steps = [i * 83129 for i in range(1, 20)] + [1662500]
        history, selection = [], Selection()
        for i, update in enumerate(steps):
            score = float(2 if i < 9 else 1)
            end = update == 1662500
            selection.observe(score, update, cycle_end=end, patience=plan.patience,
                              min_delta=plan.min_delta)
            metrics = dict(windows=[2]*3, people=[1]*3, rmse=[score]*3, mae=[score]*3)
            history.append(dict(update=update, cycle_end=end, score=score, rmse=[score]*3,
                                alarm_bce=None, cohorts={c: metrics for c in DEVELOPMENT}))
        state = dict(history=history, selection=asdict(selection), performance=[dict(update=1662500)])
        self.assertEqual(validate_history(state, plan, 1662500, DEVELOPMENT), steps[9])
        for invalid in (history[:-1], history+[history[-1]], history[1:]):
            with self.assertRaises(ValueError):
                validate_history(dict(state, history=invalid), plan, 1662500, DEVELOPMENT)

    def test_development_pins_and_full_support(self):
        if __package__:
            from .test_frozen_outer_points import generated
        else:
            from test_frozen_outer_points import generated
        blocks = {r: [generated(c, r) for c in sorted(DEVELOPMENT)] for r in ("train", "validation")}
        a = self.a
        a.pack = self.root / "synthetic.npz"
        write_pack(blocks, a.digest, a.pack)
        a.pack_sha256 = pin(a.pack)
        data = datasets(read_pack(a.pack, a.digest))
        a.input_digest = input_digest(data["train"], data["validation"])
        train, val = tx._development(a)
        self.assertEqual(input_digest(train, val), a.input_digest)
        for key in ("input_digest", "pack_sha256", "digest"):
            with patch.object(a, key, "e"*64), self.assertRaises(ValueError):
                tx._development(a)

    def test_source_and_exclusive_output(self):
        source = self.root / "source"
        source.mkdir()
        entry = source / "train_timexer.py"
        entry.write_bytes(Path(tx.__file__).read_bytes())
        manifest = self.root / "SHA256SUMS"
        manifest.write_text(pin(entry)+"  source/train_timexer.py\n")
        self.assertEqual(verify_source(self.root, manifest, entry.name), pin(manifest))
        (source / "extra").touch()
        with self.assertRaises(ValueError):
            verify_source(self.root, manifest, entry.name)
        with tx._reservation(self.root, self.a):
            with self.assertRaises(BlockingIOError), tx._reservation(self.root, self.a):
                self.fail()
        with patch.object(self.a, "output", self.arms / "matched"), self.assertRaises(ValueError):
            self.execute()
        self.a.output.symlink_to(self.root / "missing")
        with self.assertRaises(ValueError):
            self.execute()

    def test_real_pause_resume_and_cycle_end(self):
        self.pause()
        final = self.execute()
        self.assertEqual(final["validations"], 2)
        state = read_state(self.a.output)
        self.assertTrue(state["history"][-1]["cycle_end"])
        self.assertTrue(all(row["alarm_bce"] is None for row in state["history"]))
        self.assertEqual(state["config"]["plan"]["architecture"], "timexer")
        ref = self.root / "direct"
        native.fit(self.train, self.val, SMALL, ref, until_update=4, digest=self.a.digest,
                   expected={"Ohio"}, device="cpu")
        original = read_state(ref)
        self.assertEqual(state["history"], original["history"])
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(state[key], original[key], rtol=0, atol=0)

    def test_retained_best_in_staged_source(self):
        version = dict(commit=None, dirty=None)
        with patch.object(native, "_version", return_value=version):
            initial = self.pause()["best"]
            # Deliberately worse evaluation leaves the previous validation selected.
            score = float(int(initial["report"]["score"]) + 10)
            row = dict(initial["report"]["cohorts"]["Ohio"], rmse=[score]*3)
            report = dict(initial["report"], score=score, rmse=[score]*3, cohorts={"Ohio": row})
            with patch.object(native, "evaluate", return_value=report):
                self.assertEqual(self.execute()["validations"], 2)
        latest = read_state(self.a.output)
        self.assertEqual(latest["version"], version)
        self.assertEqual(latest["selection"]["best_update"], 2)
        saved = torch.load(self.a.output / "best.pt", weights_only=True, map_location="cpu")
        for best in (latest["best"], saved):
            self.assertEqual(best["version"], version)
            self.assertEqual(best["update"], initial["update"])
            torch.testing.assert_close(best["model"], initial["model"], rtol=0, atol=0)

    def test_reject_version_edits_at_both_boundaries(self):
        version = dict(commit="a"*40, dirty=False)
        with patch.object(native, "_version", return_value=version):
            clean = self.pause()
            for targets in (("latest",), ("embedded",), ("standalone",), ("embedded", "standalone")):
                for wrong in (None, dict(commit=version["commit"]), dict(version, extra=0),
                              dict(version, commit="b"*40), dict(version, dirty=True),
                              dict(version, dirty=0), dict(commit=None, dirty=None)):
                    with self.subTest(targets=targets, wrong=wrong):
                        latest = dict(clean, best=clean["best"].copy())
                        saved = clean["best"].copy()
                        records = dict(latest=latest, embedded=latest["best"], standalone=saved)
                        for name in targets:
                            if wrong is None:
                                records[name].pop("version")
                            else:
                                records[name]["version"] = wrong
                        torch.save(latest, self.a.output / "latest.pt")
                        torch.save(saved, self.a.output / "best.pt")
                        self.a.resume_sha256 = tx._snapshot(self.a.output)
                        with patch.object(native, "fit", side_effect=AssertionError), self.assertRaises(ValueError):
                            self.execute()
                        # Post-save verification must also reject these bytes without a prior pin.
                        with self.assertRaises(ValueError):
                            tx._verify(self.a.output, self.train, SMALL, clean["config"], {"Ohio"},
                                       self.a.start, device="cpu")

    def test_before_validation_and_interrupted_checkpoint(self):
        self.a.until = 1
        self.execute()
        self.assertFalse((self.a.output / "best.pt").exists())
        with self.assertRaises(ValueError):
            self.execute()
        state = read_state(self.a.output)
        state["status"] = "checkpoint"
        torch.save(state, self.a.output / "latest.pt")
        p = self.a.output / "progress.json"
        p.write_text(json.dumps(dict(json.loads(p.read_bytes()), status="checkpoint")))
        self.a.start, self.a.until = 1, 3
        self.a.resume_sha256 = tx._snapshot(self.a.output)
        self.assertEqual(self.execute()["validations"], 1)

    def test_pin_before_deserialization_and_incomplete_files(self):
        self.pause()
        best = self.a.output / "best.pt"
        with patch.object(torch, "load", side_effect=AssertionError):
            with patch.object(self.a, "resume_sha256", "e"*64), self.assertRaises(ValueError):
                self.execute()
            best.unlink()
            with self.assertRaises(ValueError):
                self.execute()
            best.symlink_to(self.a.output / "latest.pt")
            with self.assertRaises(ValueError):
                self.execute()

    def test_reject_even_when_structurally_bad_file_is_repinned(self):
        path = self.a.output / "latest.pt"
        self.pause()

        def reject(edit):
            state = read_state(self.a.output)
            edit(state)
            torch.save(state, path)
            self.a.resume_sha256 = tx._snapshot(self.a.output)
            with patch.object(native, "fit", side_effect=AssertionError), self.assertRaises(ValueError):
                self.execute()
            path.write_bytes(clean)

        clean = path.read_bytes()
        reject(lambda s: s["optimizer"]["param_groups"].reverse())
        reject(lambda s: s["optimizer"]["param_groups"][1]["params"].pop())
        reject(lambda s: next(iter(s["optimizer"]["state"].values()))["exp_avg"].fill_(float("nan")))
        reject(lambda s: s["config"]["plan"].update(architecture="matched"))
        reject(lambda s: s["config"].update(inputs="a"*64))
        reject(lambda s: s["scheduler"].update(last_epoch=99))
        reject(lambda s: s.update(draws=1))
        reject(lambda s: s["history"][0].update(alarm_bce=[0., 0.]))
        reject(lambda s: s["rng"].update(torch=torch.zeros(1, dtype=torch.uint8)))
        marker = self.a.output / "progress.json"
        marker.write_text(json.dumps(dict(json.loads(marker.read_bytes()), update=2)))
        self.a.resume_sha256 = tx._snapshot(self.a.output)
        with self.assertRaises(ValueError):
            self.execute()
