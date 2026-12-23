"""Generated source records and local temporary directories only."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_development_pack as builder
from data.windows import Settings
from pipeline.native_data import prepare
from pipeline.native_pack import read_pack
from trainers.native_pilot import PLAN
from trainers.verified_validation import read_verified_validation

if __package__:
    from . import test_outer_manifest as fixture
else:
    import test_outer_manifest as fixture


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise native assignment and temporal boundaries with synthetic
        # inventory only. The split still includes all outer membership.
        with patch.object(fixture, "prepare", side_effect=lambda root, **kw:
                          prepare(root, evaluation=False)):
            cls.blocks, cls.split = fixture.synthetic()

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "synthetic-private"
        self.root.mkdir()
        self.out = self.base / "new"

    def build(self, blocks=None):
        with patch("pipeline.native_data.prepare", return_value=(
                self.blocks if blocks is None else blocks, self.split)) as mock:
            result = builder.build(self.root, self.out)
            mock.assert_called_once_with(self.root.resolve(), settings=Settings(seed=42),
                                         evaluation=False)
            return result

    def test_full_roundtrip_and_reproducibility(self):
        result = self.build()
        self.assertEqual(result["split"], self.split)
        self.assertEqual(set(result["counts"]), {"train", "validation"})
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual({p.name for p in self.out.iterdir()}, {"development.npz", "receipt.json"})
        for p in self.out.iterdir():
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
        text = (self.out / "receipt.json").read_text()
        self.assertEqual(json.loads(text), result)
        self.assertNotIn(str(self.root), text)
        pins = {k: result[k] for k in ("split", "archive_sha256", "inputs", "scaler_sha256",
                                       "train_windows", "validation_windows")}
        checked = read_verified_validation(self.out / "development.npz", plan=PLAN, **pins)
        self.assertEqual(checked.validation_digest, result["validation_digest"])
        self.out = self.base / "again"
        self.assertEqual(result, self.build())

    def test_reject_extra_roles_missing_cohort_and_markers(self):
        for role in ("test", "holdout"):
            with self.assertRaises(ValueError):
                self.build({**self.blocks, role: []})
        blocks = deepcopy(self.blocks)
        blocks["train"] = [s for s in blocks["train"] if s.cohort != "Ohio"]
        with self.assertRaises(ValueError):
            self.build(blocks)
        for key, value in (("partition", "test"), ("scenario", "no_events"),
                           ("_chronos_sample", True), ("cfg", Settings(seed=43))):
            blocks = deepcopy(self.blocks)
            setattr(blocks["validation"][0], key, value)
            with self.assertRaises(ValueError):
                self.build(blocks)
        self.assertEqual(list(self.base.iterdir()), [self.root])

    def test_roundtrip_drift_cleanup(self):
        for role in ("train", "validation"):
            def corrupt(stream, split):
                blocks = read_pack(stream, split)
                blocks[role][0].values[-1] += 1
                return blocks
            with patch("pipeline.native_pack.read_pack", side_effect=corrupt), self.assertRaises(ValueError):
                self.build()
            self.assertEqual(list(self.base.iterdir()), [self.root])
        with patch("build_development_pack.json.dump", side_effect=OSError), self.assertRaises(OSError):
            self.build()
        self.assertEqual(list(self.base.iterdir()), [self.root])

    def test_no_replacement_even_after_race(self):
        promote = builder._promote

        def race(stage, dest):
            dest.mkdir()
            promote(stage, dest)

        with patch.object(builder, "_promote", side_effect=race), self.assertRaises(OSError):
            self.build()
        self.assertFalse(list(self.out.iterdir()))
        with self.assertRaises(ValueError):
            self.build()
        self.out.rmdir()
        self.out.symlink_to(self.base / "absent")
        with self.assertRaises(ValueError):
            self.build()
        self.assertTrue(self.out.is_symlink())

    def test_sanitized_cli_failure(self):
        result = subprocess.run([sys.executable, "-B", str(Path(builder.__file__).resolve()),
                                 "--root", str(self.root), "--output", str(self.out)],
                                cwd=self.base, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"Development pack build failed.\n")
        self.assertFalse(result.stderr)
        self.assertEqual(list(self.base.iterdir()), [self.root])
