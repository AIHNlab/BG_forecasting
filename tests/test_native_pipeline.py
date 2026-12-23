import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from data.windows import Settings
from pipeline.native_data import prepare, datasets


class EndToEndTests(unittest.TestCase):
    def test_native_inventory_to_validation_and_frozen_evaluation(self):
        base = "Tidepool_SAP100"
        cfg = Settings(steps=48, stride=12)
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name in ("train", "test"):
                folder = Path(directory) / "Tidepool Data" / ("Tidepool-JDRF-SAP100-" + name)
                content = folder / (name + "-data")
                content.mkdir(parents=True)
                paths[name] = content / (name + "_example.csv")
                (folder / f"SAP100-{name}-metadata-summary.csv").write_text(
                    "file_name,ageStart\n" + paths[name].name + ",36\n")
            def populate(period, start, n):
                times = pd.date_range(start, periods=n, freq="5min")
                pd.DataFrame(dict(time=times, type="cbg", value=110 if period=="train" else 200,
                                  units="mg/dL", normal=0., carbInput=0.)).to_csv(paths[period], index=False)
            populate("train", "2021-01-01", 12*288)
            # A malformed test file cannot affect development.
            paths["test"].write_text("unreadable")
            blocks, digest = prepare(directory, cfg, sources=[base])
            self.assertEqual(set(blocks), {"train", "validation"})
            train = datasets(blocks)["train"]
            self.assertTrue(train.augment)
            self.assertEqual(train.stats.mean[0], 110.)
            populate("test", "2021-01-13", 2*288)
            all_blocks, checked = prepare(directory, cfg, sources=[base], evaluation=True)
            self.assertEqual(digest, checked)
            with patch("data.windows.StandardScaler.partial_fit", side_effect=AssertionError):
                test = datasets(all_blocks, frozen=train.stats.state())["test"]
                self.assertEqual(test[0]["future"][0], 200.)
                self.assertEqual(test.stats.mean[0], 110.)
            populate("test", "2021-01-12", 2*288)
            with self.assertRaisesRegex(ValueError, "overlap"):
                prepare(directory, cfg, sources=[base], evaluation=True)
