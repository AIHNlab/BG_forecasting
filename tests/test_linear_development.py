from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings
from linear_development import run, validate
from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack, write_pack
from trainers.native_run import input_digest


def example(name, role, size=90):
    dataset = "Ohio2018" if name == "Ohio" else name
    c = Clinical(dataset, "type1", True, "pump", False, "female", 27., 21.)
    r = Recording(dataset, role, "visit", Path(), c)
    times = pd.date_range("2023-01-01", periods=size, freq=f"{r.cadence}min")
    values = 100. + np.arange(size) * r.cadence / 5
    return Series(r, role, pd.DataFrame(dict(timestamp=times, cbg=values)), Settings())


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        pack = root / "fixture.npz"
        blocks = {role: [example(c, role) for c in sorted(DEVELOPMENT)]
                  for role in ("train", "validation")}
        digest = "a" * 64
        write_pack(blocks, digest, pack)
        data = datasets(read_pack(pack, digest))
        ordered = input_digest(data["train"], data["validation"])
        self.out = root / "report"
        self.args = ["--pack", str(pack), "--pack-sha256", sha256(pack.read_bytes()).hexdigest(),
                     "--digest", digest, "--input-digest", ordered, "--output", str(self.out)]

    def test_shared_validation(self):
        report = run(self.args)
        self.assertEqual(json.loads((self.out / "linear.json").read_text()), report)
        self.assertEqual(report["validation_origins"], 7*67 + 2*83)
        metrics = report["validation"]
        for method in ("global", "local", "persistence"):
            rows = metrics[method]["cohorts"]
            self.assertEqual(set(rows), DEVELOPMENT)
            self.assertEqual(rows["Ohio"]["windows"], [61, 55, 43])
            self.assertEqual(rows["AI4Food"]["windows"], [81, 79, 75])
            self.assertEqual(rows["Ohio"]["people"], [1, 1, 1])
        np.testing.assert_allclose(metrics["persistence"]["rmse"], [6, 12, 24], atol=.001)
        for method in ("global", "local"):
            self.assertLess(metrics[method]["score"], .001)
        with self.assertRaises(FileExistsError):
            run(self.args)
        expected = report["train_measured"]
        metrics["local"]["cohorts"]["Ohio"]["windows"][0] -= 1
        with self.assertRaises(ValueError):
            validate(metrics, expected)

    def test_distinct_cohort_means(self):
        # Distinct cohort offsets plus noise separate local and pooled fits.
        from trainers.native_linear import Linear

        blocks = {}
        for role in ("train", "validation"):
            rows = [example(c, role, 180) for c in ("Ohio", "T1DEXI")]
            for i, row in enumerate(rows):
                noise = np.random.default_rng(i + (2 if role == "validation" else 0)).normal(size=len(row.times))
                row.values = 100 + 50*i + noise
            blocks[role] = rows
        data = datasets(blocks)
        result = Linear(data["train"]).evaluate(data["validation"])
        self.assertNotAlmostEqual(result["local"]["score"], result["global"]["score"])

    def test_bad_hash_split_or_order(self):
        for index in (3, 5, 7):
            args = self.args.copy()
            args[index] = "b" * 64
            args[-1] += str(index)
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((Path(args[-1]) / "linear.json").exists())

    def test_unapproved_partition_never_scored(self):
        with patch("pipeline.native_pack.read_pack", return_value={"test": []}), \
                patch("trainers.native_linear.Linear.evaluate") as evaluate:
            with self.assertRaises(ValueError):
                run(self.args)
            evaluate.assert_not_called()
