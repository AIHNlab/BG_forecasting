"""Cross-check coefficient freeze, evaluation identity and aligned horizon statistics."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, Windows, TrainingStats
from trainers.frozen_linear import freeze_linear, load_linear, reference_stats, reference_batches
from trainers.native_linear import Linear
from trainers.native_metrics import Metrics
from trainers.origin_stats import ValidationRows, participant_stats
from trainers.validation_perturbations import validation_view


class FrozenLinearTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"weights.npz"
        train, validation = [], []
        for kind, series in (("train",train), ("validation",validation)):
            for name,step in (("Ohio2018",5), ("AI4Food",15)):
                rec = Recording(name,kind,"one",None,Clinical(name))
                times = pd.date_range("2023",periods=137,freq=f"{step}min")
                t = times + pd.to_timedelta(np.arange(len(times))%5 * 20,unit="s")
                df = pd.DataFrame(dict(timestamp=t,cbg=110+10*np.sin(np.arange(len(t))))).drop(88)
                series.append(Series(rec,kind,df,Settings(steps=72)))
        stats = TrainingStats(train)
        self.train = Windows(train,stats,augment=True)
        self.val = Windows(validation,stats)
        self.model = Linear(self.train)
        self.names = {s.cohort for s in train}
        self.meta = dict(split="a"*64,inputs="b"*64,source="c"*64,cohorts=self.names)
        self.sha = freeze_linear(self.path,self.model,**self.meta)
        self.kw = dict(self.meta,expected_sha256=self.sha,cfg=self.train.cfg,stats=stats.state())
        self.frozen = load_linear(self.path,**self.kw)

    def test_prediction_and_reference_identity(self):
        for name, mat in self.frozen.weights.items():
            np.testing.assert_equal(mat,self.model.weights[name])
            self.assertFalse(mat.flags.writeable)
        for view in (self.val,validation_view(self.val,"cgm_outage_30")):
            orig = self.model.evaluate(view,batch_size=31)
            self.assertEqual(orig,self.frozen.evaluate(view,batch_size=31))
            dataloader = DataLoader(ValidationRows(view),batch_size=11)
            zeros = participant_stats(view,((b,torch.zeros_like(b["future"])) for b in dataloader))
            for kind in ("global","local","persistence"):
                metric = Metrics()
                for batch,y in reference_batches(self.frozen,view,source=kind,batch_size=31):
                    metric.add(batch,y)
                np.testing.assert_allclose(metric.report(self.names)["rmse"],orig[kind]["rmse"],rtol=1e-12)
                rows = reference_stats(self.frozen,view,source=kind,batch_size=31)
                self.assertEqual([(r.count,r.origin_fingerprint) for r in rows],
                                 [(r.count,r.origin_fingerprint) for r in zeros])
                for row in rows:
                    ix = (30,60,120).index(row.minutes)
                    self.assertAlmostEqual(np.sqrt(row.squared_error_sum/row.count),
                                           orig[kind]["cohorts"][row.cohort]["rmse"][ix],places=9)

    def test_reject_replacement_mixed_inputs_and_incomplete_fits(self):
        with self.assertRaises(FileExistsError):
            freeze_linear(self.path,self.model,**self.meta)
        for bad in (dict(expected_sha256="0"*64),dict(split="b"*64),dict(inputs="a"*64),
                    dict(source="a"*64),dict(cfg=replace(self.val.cfg,target_seconds=90)),
                    dict(stats=dict(self.kw["stats"],mean=[1.,2.,3.])),dict(cohorts={"Ohio"})):
            with self.assertRaises(ValueError):
                load_linear(self.path,**{**self.kw,**bad})
        with self.assertRaises(ValueError):
            next(reference_batches(self.frozen,self.train,source="global"))
        self.model.weights["Ohio"][0,11] = np.nan
        with self.assertRaises(ValueError):
            freeze_linear(self.path.with_name("bad"),self.model,**self.meta)
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            load_linear(self.path,**self.kw)
