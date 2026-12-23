from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from architectures.iTransformerMasked import EncoderModel
from data.clinical import Clinical, baseline
from data.dataset import SequenceDataset
from data.history import history
from data.recordings import inventory

NOW = pd.Timestamp("2021-01-02 12:00")


def at(minutes):
    return NOW + pd.Timedelta(minutes=minutes)


class HistoryTests(unittest.TestCase):
    def test_origin_cutoff_and_late_entries(self):
        frame = pd.DataFrame({
            "timestamp": [at(-5), at(-1), at(0), at(1), at(5)],
            "available_at": [at(-5), at(2), at(0), at(1), at(5)],
            "cbg": [99, None, 101, 104, 105],
            "bolus": [1, 2, None, 3, 4],
            "carbInput": [None, 10, None, 20, 30],
        })
        result = history(frame, NOW, cadence=5, steps=3)
        frame.loc[frame.available_at > NOW, ["bolus", "carbInput", "cbg"]] = 999
        pd.testing.assert_frame_equal(result, history(frame, NOW, cadence=5, steps=3))
        self.assertEqual(result.bolus.sum(), 1)
        self.assertTrue(result.carbInput.isna().all())
        self.assertEqual(result.cbg.iloc[-1], 101)
        self.assertTrue(pd.isna(result.cbg.iloc[0]))

    def test_sparse_bins_and_conflicts(self):
        frame = pd.DataFrame({"timestamp": [at(-5), at(-5), at(-1), at(0)],
                              "cbg": [98, 97, None, 100], "bolus": [None, None, 1, 2]})
        out = history(frame, NOW, cadence=5, steps=2)
        self.assertTrue(pd.isna(out.cbg.iloc[0]))
        self.assertEqual(out.bolus.iloc[1], 3)
        with self.assertRaises(ValueError):
            history(frame, at(-5), cadence=5, steps=2)

    def test_mask_before_interpolation(self):
        frame = pd.DataFrame({"timestamp": [at(-30), at(-15), NOW], "cbg": [90, 120, 150]})
        out = history(frame, NOW, cadence=15, steps=7)
        self.assertEqual(out.cbg.tolist(), list(range(90, 151, 10)))
        self.assertEqual(out.measured.sum(), 3)
        masked = history(frame, NOW, cadence=15, steps=7, hidden=[at(-15)])
        self.assertTrue(masked.cbg.iloc[1:-1].isna().all())
        frame.loc[1, "cbg"] = 999
        pd.testing.assert_frame_equal(masked, history(frame, NOW, cadence=15, steps=7,
                                                      hidden=[at(-15)]))
        gap = history(frame.drop(1), NOW, cadence=15, steps=7)
        self.assertEqual(gap.interpolated.sum(), 0)

    def test_15_minute_left_boundary(self):
        frame = pd.DataFrame({"timestamp": pd.date_range(end=NOW, periods=8, freq="15min"),
                              "cbg": 100})
        out = history(frame, NOW, cadence=15, steps=24)
        self.assertEqual(out.measured.sum(), 8)
        self.assertTrue(out.cbg.iloc[:2].isna().all())
        self.assertEqual(out.interpolated.sum(), 14)


class RecordTests(unittest.TestCase):
    def test_no_overwrite_and_no_pooling_people(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Glucobench"
            folder.mkdir()
            (folder / "colas.csv").write_text("id,time,gl,age,gender,BMI\na,2020-01-01,100,35,1,20\n")
            (folder / "iglu.csv").write_text("id,time,gl\na,2020-01-01,101\nb,2020-01-01,102\n")
            records = inventory(tmp, ["Glucobench_Colas", "Glucobench_Broll"])
            self.assertEqual(len(records), 3)
            record = records["Glucobench_Broll", "a", "source"]
            signals, fields = record.inputs(record.read(), "2020-01-01", steps=1)
            self.assertEqual(signals.cbg.tolist(), [101])
            self.assertEqual(fields["insulin_treatment"], "no_insulin")
            with self.assertRaises(ValueError):
                inventory(tmp, ["Glucobench_Broll"] * 2)

    def test_tidepool_full_identifier_and_repeated_period(self):
        with TemporaryDirectory() as tmp:
            for period in ("train", "test"):
                root = Path(tmp) / "Tidepool Data" / ("Tidepool-JDRF-SAP100-" + period)
                folder = root / (period + "-data")
                folder.mkdir(parents=True)
                for suffix, person in [("", "abcde1"), ("-2", "abcde2")]:
                    name = f"{period}_{person}.csv"
                    (folder / name).touch()
                    (root / f"SAP100-{period}{suffix}-metadata-summary.csv").write_text(
                        f"file_name,ageStart,ageEnd\n{name},22,23\n")
            records = inventory(tmp, ["Tidepool_SAP100"])
            self.assertEqual(len(records), 4)
            self.assertEqual(len({r.participant_key for r in records.values()}), 2)
            self.assertTrue(all(r.clinical.age == 22 for r in records.values()))

    def test_clinical_sources_and_availability(self):
        a = baseline("Glucobench_Colas", {"T2DM": True, "diagonosis_type": "type2"})
        b = baseline("Glucobench_Colas", {"T2DM": False})
        self.assertEqual(a, b)
        self.assertEqual(baseline("AI4Food", {"insulin_treatment": "no_insulin"}).treatment(),
                         "unknown_insulin_treatment")
        self.assertEqual(baseline("Glucobench_Broll", {}).treatment(), "no_insulin")
        self.assertEqual(baseline("T1DEXI", {"device_type": "closed_loop"}).treatment(),
                         "insulin_unspecified")
        self.assertEqual(Clinical("late", "type1", available_at=at(1)).tokens(NOW),
                         Clinical("absent").tokens(NOW))


def encoder(support):
    return EncoderModel(SimpleNamespace(patch_size=4, d_model=8, n_features=3,
                        embed="fixed", freq="h", dropout=0., include_metadata=True,
                        factor=1, n_heads=1, d_ff=8, e_layers=1, activation="gelu",
                        clinical_training_tokens=support))


class EncoderTests(unittest.TestCase):
    def test_encoder_receives_exactly_five_fields(self):
        fields = baseline("Glucobench_Weinstock", {"InsDeliveryMethod": "Injections"}).tokens(NOW)
        x = np.ones((20, 1))
        ds = SequenceDataset(x, x == 0, x, x == 0, 8, 4, 1, 1, 1, ["cbg"], ["cbg"],
                             "cbg", 4, 0, 0, 0, dict(fields, device_type="closed_loop"))
        self.assertEqual(ds.metadata, fields)
        model = encoder(["type1", "injections", "no_insulin", "unknown_insulin_treatment"])
        batch = default_collate([ds.metadata])
        embedded = model.embed_metadata(batch, 1)
        self.assertEqual(tuple(embedded.shape), (1, 5, 8))
        torch.testing.assert_close(embedded[:, 2:3], model.categorical_tokens["injections"])
        batch["insulin_treatment"] = ["no_insulin"]
        changed = model.embed_metadata(batch, 1)
        self.assertEqual((changed != embedded).any(-1).tolist(), [[False, False, True, False, False]])
        model.include_metadata = False
        torch.testing.assert_close(model.embed_metadata(batch, 1), model.embed_metadata(None, 1))

    def test_unseen_and_legacy_tokens(self):
        model = encoder(["insulin_unspecified"])
        torch.testing.assert_close(model._clinical_token("insulin_treatment", "injections"),
                                   model.categorical_tokens["insulin_unspecified"])
        self.assertEqual(model._clinical_token("insulin_treatment", "no_insulin").abs().sum(), 0)
        self.assertNotIn("injections", encoder(None).categorical_tokens)
