"""All-source synthetic outer verification. No study paths, inference or fitting."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.partitions import HOLDOUT, TEMPORAL
from data.recordings import Recording
from data.windows import Series, Settings, STEP
from pipeline.native_data import DEVELOPMENT, SOURCES, prepare
from pipeline.outer_manifest import outer_manifest, verify_outer


def synthetic():
    frames = {}

    def add(person, visit, day, n=56):
        r = Recording(name, person, visit, Path("unused"), Clinical(name, "type1", True, age=30.))
        time = pd.date_range("2020-01-01", periods=n, freq=f"{r.cadence}min", tz="UTC")
        time += pd.Timedelta(days=day)
        frames[r] = pd.DataFrame(dict(timestamp=time, available_at=time, cbg=100.+np.arange(n)%10,
                                      bolus=1., carbInput=10., bolus_gap=False))

    for name in SOURCES:
        if name in TEMPORAL:
            a, b = ("training", "testing") if name.startswith("Ohio") else ("train", "test")
            add(name, a, 0, 12*288)
            add(name, b, 12)
        elif name in HOLDOUT:
            add("1", "v", 0)
            add("2", "short", 0, 3)
        else:
            start = {"AI4Food": 84960, "Shanghai_T2DM": 2088}.get(name, 1)
            for j in range(start, start+3):
                add(str(j), str(j), 0)

    def files(path, pattern):
        if path.name == "T1DEXI-training":
            return [Path("1.csv"), Path("2.csv")]
        if path.name == "T1DEXI-testing":
            return [Path("3.csv")]
        raise AssertionError("Unexpected lookup")

    catalog = {r.key: r for r in frames}
    with patch("pipeline.native_data.inventory", return_value=catalog), patch.object(
            Path, "glob", files), patch("pipeline.native_data.read_groups",
                                       side_effect=lambda rs: ((r, frames[r]) for r in rs)):
        return prepare("unused", evaluation=True)


class OuterTests(unittest.TestCase):
    def setUp(self):
        self.blocks, self.split = synthetic()
        self.manifest = outer_manifest(self.blocks, split=self.split)
        frozen = dict(mean=[110., 1., 10.], scale=[10., 1., 2.], count=[120, 6, 4], tokens=["type1"])
        scaler = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        self.options = dict(role="test", split=self.split, expected_split=self.split,
                            expected_content_sha256=self.manifest.content_sha256,
                            frozen=frozen, scaler_sha256=scaler)

    def verify(self, **changes):
        return verify_outer(self.blocks, **(self.options | changes))

    def test_full_scope_and_independent_scaler(self):
        for group in self.blocks.values():
            group.reverse()
        with patch("data.windows.TrainingStats.__init__", side_effect=AssertionError):
            for role, cohorts in (("test", DEVELOPMENT), ("holdout", HOLDOUT)):
                view = self.verify(role=role)
                self.assertEqual(view.partition, role)
                self.assertFalse(view.augment or view.withhold)
                self.assertEqual({s.cohort for s in view.series}, cohorts)
                self.assertEqual(view.stats.state(), self.options["frozen"])
                self.assertTrue(all(s.partition == role for s in view.series))
        report = self.manifest.coverage
        for name in HOLDOUT:
            self.assertEqual(report["holdout"][name]["zero_origins"], 1)
            self.assertEqual(report["holdout"][name]["visits"], 2)
        self.assertIn("Ohio2018", report["test"])
        self.assertIn("Ohio2020", report["test"])
        self.assertNotIn("Ohio2018", repr(self.manifest))
        self.assertNotIn(self.split, repr(self.manifest))

    def test_independent_pins(self):
        bad = "a"*64
        for change in (dict(role="train"), dict(role="validation"), dict(split=bad),
                       dict(expected_split=bad), dict(expected_content_sha256=bad),
                       dict(scaler_sha256=bad), dict(split=bad, expected_split=bad),
                       dict(frozen=self.options["frozen"] | dict(tokens=[]))):
            with self.assertRaises(ValueError):
                self.verify(**change)

    def test_all_partitions_and_zero_origin_visit_are_bound(self):
        for group in self.blocks.values():
            s = group[0]
            s.values[1] += 1
            with self.assertRaisesRegex(ValueError, "approved content"):
                self.verify()
            s.values[1] -= 1
        group = self.blocks["holdout"]
        short = next(s for s in group if not len(s.origins))
        short.values[0] += 1
        with self.assertRaisesRegex(ValueError, "approved content"):
            self.verify()
        group.remove(short)
        with self.assertRaisesRegex(ValueError, "source split"):
            self.verify()

    def test_content_and_provenance(self):
        s = self.blocks["test"][0]
        for attr in ("scenario", "scenario_seed", "_chronos_support", "_chronos_split",
                     "_chronos_sample", "sample", "withhold"):
            with patch.object(s, attr, False, create=True), self.assertRaises(ValueError):
                self.verify()
        changed = replace(s.record.clinical, age=31., available_at=pd.Timestamp("2020", tz="UTC"))
        for field, value in (("record", replace(s.record, clinical=changed)), ("tz", None),
                             ("conflicts", 2), ("gaps", {"bolus": s.times[:1]}),
                             ("cfg", replace(Settings(), stride=2)), ("cadence", 1),
                             ("origins", s.origins[::2]), ("partition", "validation"),
                             ("start", s.start + 1)):
            with self.subTest(field=field), patch.object(s, field, value), self.assertRaises(ValueError):
                self.verify()
        for i, change in enumerate((-1, 1, 1.)):
            a = s.events["bolus"][i]
            a[0] += change
            with self.assertRaises(ValueError):
                self.verify()
            a[0] -= change

    def test_ohio_and_other_participant_boundaries(self):
        for group in self.blocks.values():
            for s in group:
                if s.record.dataset == "Ohio2020":
                    s.record = replace(s.record, person="Ohio2018")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            outer_manifest(self.blocks, split=self.split)
        for group in self.blocks.values():
            for s in group:
                if s.record.dataset == "Ohio2020":
                    s.record = replace(s.record, person="Ohio2020")
        train = next(s for s in self.blocks["train"] if s.record.dataset == "T1DEXI")
        test = next(s for s in self.blocks["test"] if s.record.dataset == "T1DEXI")
        test.record = replace(test.record, person=train.record.person)
        with self.assertRaisesRegex(ValueError, "overlapping|crosses"):
            self.verify()

    def test_missing_source_wrong_cadence_and_role(self):
        item = next(s for s in self.blocks["holdout"] if s.record.dataset == "Shanghai_T1DM"
                    and len(s.origins))
        dense = pd.DataFrame(dict(timestamp=pd.date_range("2020", periods=56, freq="5min"), cbg=110.))
        group = self.blocks["holdout"]
        group.remove(item)
        with self.assertRaisesRegex(ValueError, "horizons"):
            self.verify()
        group.append(Series(item.record, "holdout", dense, Settings()))
        with self.assertRaisesRegex(ValueError, "observed cadence"):
            self.verify()
        group.pop()
        item.partition = "test"
        self.blocks["test"].append(item)
        with self.assertRaisesRegex(ValueError, "transfer role"):
            self.verify()

    def test_retained_event_interval_and_cross_person_boundaries(self):
        test = next(s for s in self.blocks["test"] if s.record.dataset == "Ohio2018")
        val = next(s for s in self.blocks["validation"] if s.record.dataset == "Ohio2018")
        available = val.events["bolus"][1]
        saved = available[-1]
        available[-1] = test.times[0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.verify()
        available[-1] = saved

        train = next(s for s in self.blocks["train"] if s.record.dataset == "T1DEXI")
        other = next(s for s in self.blocks["test"] if s.record.dataset == "T1DEXI")
        later = pd.DataFrame(dict(timestamp=pd.date_range("2022", periods=56, freq="5min"), cbg=100.))
        self.blocks["test"].remove(other)
        self.blocks["test"].append(Series(replace(other.record, person=train.record.person),
                                          "test", later, Settings()))
        with self.assertRaisesRegex(ValueError, "participant crosses"):
            self.verify()

    def test_lost_official_period_duplicate_and_padding(self):
        group = self.blocks["test"]
        ohio = next(s for s in group if s.record.dataset == "Ohio2018")
        with patch.object(ohio, "record", replace(ohio.record, visit="training")):
            with self.assertRaisesRegex(ValueError, "official period"):
                self.verify()
        with patch.object(ohio, "record", replace(ohio.record, person="different")):
            with self.assertRaisesRegex(ValueError, "incomplete periods"):
                self.verify()
        group.append(ohio)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify()
        group.pop()
        with patch.object(ohio, "starts", np.array([ohio.times[0]], dtype=np.int64)), patch.object(
                ohio, "start", np.array([ohio.times[0], ohio.times[0]-STEP])):
            with self.assertRaisesRegex(ValueError, "padding"):
                self.verify()


    def test_only_independently_counted_unusable_boluses_can_straddle_files(self):
        source = "Tidepool_SAP100"
        val = next(s for s in self.blocks["validation"] if s.record.dataset == source)
        test = next(s for s in self.blocks["test"] if s.record.dataset == source)
        approved = {source: 1}
        for bad in (approved, {source: 0}, {source: True}):
            with self.assertRaises(ValueError):
                outer_manifest(self.blocks, split=self.split, audited_tails=bad)
        val.events["bolus"][1][-1] = test.times[0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.verify()
        with self.assertRaisesRegex(ValueError, "delivery count"):
            self.verify(audited_tails={source: 2})
        new = outer_manifest(self.blocks, split=self.split, audited_tails=approved)
        self.assertNotEqual(new.content_sha256, self.manifest.content_sha256)
        self.verify(expected_content_sha256=new.content_sha256, audited_tails=approved)
        with self.assertRaisesRegex(ValueError, "approved content"):
            self.verify(audited_tails=approved)
        val.events["carbInput"][1][-1] = test.times[0]
        with self.assertRaisesRegex(ValueError, "overlapping usable"):
            self.verify(audited_tails=approved)
        val.events["carbInput"][1][-1] = val.times[-1]
        val.events["bolus"][0][-1] = test.times[0]
        with self.assertRaisesRegex(ValueError, "overlapping usable"):
            self.verify(audited_tails=approved)


if __name__ == "__main__":
    unittest.main()
