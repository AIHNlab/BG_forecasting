"""CPU parity from synthetic development packs to unpacked evaluation windows."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings
from pipeline.native_data import datasets
from pipeline.native_pack import read_pack, write_pack
from train_development import checkpoint
from train_matched import matched_history
from trainers.native import Plan, evaluate, fit, forward, restore
from trainers.native_run import input_digest


DIGEST = "b" * 64


def generated(role, day, *, events=False, slow=False):
    dataset = "Shanghai_T1DM" if slow else "Ohio2018"
    clinical = Clinical(dataset, "type1", True, "pump", False, "female", 35., 24.)
    if slow:
        clinical = Clinical(dataset, "type2", sex="other")
    record = Recording(dataset, "generated", "source", Path("unused"), clinical)
    i = np.arange(18 if slow else 48)
    times = pd.date_range("2024-01-01", periods=len(i), tz="UTC",
                          freq="15min" if slow else "5min") + pd.Timedelta(days=day)
    frame = pd.DataFrame(dict(timestamp=times, cbg=100. + i + day))
    if events:
        frame["bolus"] = np.where(i % 12 == 0, i + 1., np.nan)
        frame["carbInput"] = np.where(i % 10 == 0, i + 10., np.nan)
    return Series(record, role, frame, Settings())


class FrozenParity(unittest.TestCase):
    def test_packed_best_to_unpacked_series(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = dict(train=[generated("train", 0, events=True)],
                          validation=[generated("validation", 1)])
            archive = root / "generated.npz"
            write_pack(source, DIGEST, archive)
            packed = datasets(read_pack(archive, DIGEST))
            train, val = packed["train"], packed["validation"]
            for arch, mode in (("native", "full"), ("native", "cgm"), ("matched", "none")):
                with self.subTest(architecture=arch, mode=mode):
                    plan = Plan(epochs=10, batch_size=4, learning_rate=.001, token_size=16,
                                encoder_layers=1, weight_decay=.0001, batches_per_epoch=1,
                                lr_interval=2, architecture=arch, mode=mode)
                    path = root / mode
                    fit(train, val, plan, path, digest=DIGEST, expected={"Ohio"},
                        device="cpu", until_update=2)
                    config = dict(split=DIGEST, inputs=input_digest(train, val), plan=asdict(plan),
                                  stats=train.stats.state(), settings=asdict(train.cfg))
                    check = matched_history if arch == "matched" else checkpoint
                    history = check(path, plan, 2, config, {"Ohio"}, final=True)
                    best = path / "best.pt"
                    saved = torch.load(best, map_location="cpu", weights_only=True)
                    self.assertEqual(saved["report"], min(history, key=lambda r: r["score"]))
                    with patch("data.windows.StandardScaler.partial_fit", side_effect=AssertionError):
                        raw = datasets(dict(validation=source["validation"],
                                            test=[generated("test", 2)],
                                            holdout=[generated("holdout", 3, slow=True)]),
                                       frozen=saved["stats"])
                        model = restore(best, raw["test"], DIGEST)
                        batches = [next(iter(DataLoader(ds, batch_size=4)))
                                   for ds in (val, raw["validation"])]
                        self.assertFalse(torch.equal(batches[0]["origin"], batches[1]["origin"]))
                        for index in range(4):
                            self.assertEqual(val[index]["metadata"], raw["validation"][index]["metadata"])
                        for key in ("x", "future", "observed", "masked", "padding"):
                            torch.testing.assert_close(batches[0][key], batches[1][key],
                                                       rtol=0, atol=0, equal_nan=True)
                        with torch.no_grad():
                            a, b = [forward(model, batch) for batch in batches]
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                        for role, name in (("validation", "Ohio"), ("test", "Ohio"),
                                           ("holdout", "Shanghai_T1DM")):
                            report = evaluate(model, raw[role], 4, expected={name})
                            self.assertTrue(np.isfinite(report["score"]))
                            self.assertEqual(report["alarm_bce"] is None, arch == "matched")
                            if role == "validation":
                                self.assertEqual(report["score"], saved["report"]["score"])
                    with self.assertRaises(ValueError):
                        restore(best, raw["test"], "c" * 64)
                    with patch.object(raw["test"], "cfg", replace(train.cfg, target_seconds=119)):
                        with self.assertRaises(ValueError):
                            restore(best, raw["test"], DIGEST)
                    with patch.object(raw["test"].stats, "support", []):
                        with self.assertRaises(ValueError):
                            restore(best, raw["test"], DIGEST)

    def test_new_modality_cannot_be_fitted_on_test(self):
        stats = datasets({"train": [generated("train", 0)]})["train"].stats.state()
        test = datasets({"test": [generated("test", 2, events=True)]}, frozen=stats)["test"]
        with self.assertRaisesRegex(ValueError, "Missing training scaler"):
            test[0]
