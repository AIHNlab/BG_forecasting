"""Generated CPU inputs only. Never invoke the actual benchmark."""
from contextlib import redirect_stderr, redirect_stdout
from copy import copy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from trainers import stage_c
from trainers.native_pilot import synthetic


class StageCTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "source"
        self.root.mkdir()
        self.out = self.root.parent / "output"
        self.digest = "a" * 64
        self.args = ["--root", str(self.root), "--output", str(self.out),
                     "--split-digest", self.digest, "--authorized-source-root", str(self.root)]
        self.blocks = {}
        for windows in synthetic(count=24):
            group = []
            for name in sorted(stage_c.EXPECTED):
                series = copy(windows.series[0])
                series.cohort = name
                group.append(series)
            self.blocks[windows.partition] = group
        self.prepare = self.enter_patch("pipeline.native_data.prepare")
        self.prepare.return_value = self.blocks, self.digest
        self.runner = self.enter_patch("trainers.development_timing.benchmark")
        self.log = StringIO()

    def enter_patch(self, name):
        mock = patch(name)
        self.addCleanup(mock.stop)
        return mock.start()

    def invoke(self):
        with redirect_stdout(self.log), redirect_stderr(self.log):
            return stage_c.main(self.args)

    def test_bounded_private_run(self):
        def benchmark(train, sample, expected, digest, directory, **kwargs):
            self.assertEqual(len(train), 9 * 24)
            self.assertEqual(len(sample), 9 * 16)
            self.assertEqual(expected, stage_c.EXPECTED)
            self.assertEqual(digest, self.digest)
            self.assertEqual(kwargs, {"block": 100, "replay": False})
            self.assertTrue(directory.is_relative_to(self.out))
            self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
            (directory / "temporary").touch()
            print("private diagnostic")
            return [dict(mode=mode, fit_seconds=2, first_write_s=0.1, timed_batches=100,
                         peak_allocated_mib=100 + i, peak_reserved_mib=200 + i,
                         validation_windows_s=10,
                         training=dict(seconds=1, loader_seconds=0.2, peak_rss_mib=300 + i,
                                       peak_allocated_mib=1, peak_reserved_mib=2,
                                       loss=9, private="generated-"))
                    for i, mode in enumerate(("full", "cgm"))]

        self.runner.side_effect = benchmark
        self.assertEqual(self.invoke(), 0)
        self.prepare.assert_called_once_with(self.root, evaluation=False)
        self.runner.assert_called_once()
        self.assertEqual(list(self.out.iterdir()), [self.out / "timing.json"])
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        report = json.loads((self.out / "timing.json").read_text())
        self.assertEqual(report, json.loads(self.log.getvalue()))
        self.assertEqual(report["timed_validation_windows"], 144)
        for i, mode in enumerate(("full", "cgm")):
            self.assertEqual(report[mode]["peak_allocated_mib"], 100 + i)
            self.assertEqual(report[mode]["peak_reserved_mib"], 200 + i)
            self.assertEqual(report[mode]["peak_rss_mib"], 300 + i)
        self.assertGreaterEqual(report["total_seconds"], report["preparation_seconds"])
        self.assertNotIn("generated-", self.log.getvalue())
        self.assertNotIn("loss", self.log.getvalue())

    def test_unavailable_memory_is_null(self):
        arm = dict(fit_seconds=2, first_write_s=0.1, timed_batches=100,
                   validation_windows_s=10, peak_allocated_mib=None, peak_reserved_mib=None,
                   training=dict(seconds=1, loader_seconds=0.2, peak_rss_mib=None))
        result = stage_c.arm_timings(arm)
        for key in ("peak_allocated_mib", "peak_reserved_mib", "peak_rss_mib"):
            self.assertIsNone(result[key])

    def test_missing_sample_horizon(self):
        series = self.blocks["validation"][0]
        original = series.targets

        def missing(origin):
            values, offsets = original(origin)
            values[11] = float("nan")
            return values, offsets

        series.targets = missing
        self.assertEqual(self.invoke(), 1)
        self.assertIn("sample horizon verification", self.log.getvalue())
        self.runner.assert_not_called()

    def test_bad_split_before_windows(self):
        with patch("pipeline.native_data.datasets") as build:
            for case in ("digest", "test", "holdout", "missing", "ineligible", "mislabel"):
                with self.subTest(case=case):
                    self.args[3] = str(self.out.parent / case)
                    blocks = {k: [copy(s) for s in v] for k, v in self.blocks.items()}
                    if case in ("test", "holdout"):
                        blocks[case] = []
                    elif case == "missing":
                        blocks["train"].pop()
                    elif case == "ineligible":
                        blocks["validation"][0].origins = []
                    elif case == "mislabel":
                        blocks["validation"][0].partition = "test"
                    self.prepare.return_value = blocks, "b" * 64 if case == "digest" else self.digest
                    self.assertEqual(self.invoke(), 1)
            build.assert_not_called()
            self.runner.assert_not_called()

    def test_private_failure_cleanup(self):
        self.runner.side_effect = RuntimeError("private diagnostic")
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertNotIn("private diagnostic", self.log.getvalue())

    def test_reject_unsafe_arguments_before_prepare(self):
        self.out.mkdir()
        self.assertEqual(self.invoke(), 1)
        self.args[3] = str(self.root / "output")
        self.assertEqual(self.invoke(), 1)
        for index, value in ((1, "relative"), (3, "relative"), (5, "bad"), (7, "/other")):
            with patch.object(self, "args", self.args.copy()):
                self.args[index] = value
                with self.assertRaises(SystemExit):
                    self.invoke()
        self.prepare.assert_not_called()
