from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Windows, Series, Settings, TrainingStats
from trainers.limited_context import visible_history, reconstruction_suffix
from trainers.reconstruction import reconstruction_loss


def pair(cadence, augment):
    name = "AI4Food" if cadence == 15 else "Ohio2018"
    config = Settings(steps=576)
    record = Recording(name, "synthetic", "one", Path(), Clinical("test"))
    i = np.arange(700)
    df = pd.DataFrame(dict(timestamp=pd.date_range("2020",periods=len(i),freq=f"{cadence}min"),
                           cbg=i%50+90., bolus=np.where(i%5==0,1.,np.nan)))
    s = Series(record,"train",df,config)
    t = Series(record,"train",df,replace(config, steps=288))
    stats = TrainingStats([s])
    return [Windows([a], stats, augment=augment) for a in (s,t)]


class ContextTests(unittest.TestCase):
    def test_visible_context_matches_separate_windows(self):
        for cadence in (5,15):
            full,short = pair(cadence,False)
            indices = [0,18,80,100,450,560,621]
            batch = default_collate([full[i] for i in indices])
            reference = default_collate([short[i] for i in indices])
            before=batch["x"].clone()
            x = visible_history(batch, 288)
            self.assertTrue((x[:,:288] == -9).all())
            self.assertTrue(torch.equal(x[:,288:],reference["x"]))
            self.assertTrue(torch.equal(before,batch["x"]))
            if cadence == 15:
                self.assertTrue(batch["interpolated"][-1,288:290].all())
                self.assertTrue((x[-1,288:290,0] == -9).all())

    def test_same_masks_and_zero_old_gradients(self):
        full,_ = pair(15,True)
        batch = default_collate([full[i] for i in range(400,416)])
        x = visible_history(batch,288)
        self.assertTrue(torch.equal(x[:,288:] == -6, batch["x"][:,288:] == -6))
        pred = torch.ones_like(x, requires_grad=True)
        loss = reconstruction_loss(*reconstruction_suffix(batch,pred,288))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue((pred.grad[:,:288] == 0).all())
        self.assertTrue((pred.grad[:,288:] != 0).any())
        for steps in (0, 25, 576):
            with self.assertRaises(ValueError):
                visible_history(batch, steps)

    def test_control_architecture_and_losses_ignore_the_prefix(self):
        from trainers.native import Plan, build, forward, losses
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        plan = Plan(epochs=8, batch_size=4, learning_rate=.001, token_size=16,
                    encoder_layers=1, weight_decay=.0001, batches_per_epoch=2,
                    lr_interval=2, ablation="context_1d")
        full, short = pair(15, True)
        with self.assertRaises(ValueError):
            build(short, plan)
        for mode in ("full", "cgm", "none"):
            control = replace(plan, mode=mode)
            bat = default_collate([full[i] for i in range(400,404)])
            torch.random.default_generator.manual_seed(11)
            model = build(full, control).eval()
            self.assertEqual(model.history_limit, 288)
            torch.random.default_generator.manual_seed(11)
            base = build(full, replace(control, ablation="none")).eval()
            for x, y in zip(model.parameters(), base.parameters()):
                self.assertTrue(torch.equal(x, y))
            old = forward(model, bat)
            expected = losses(model, bat, full.stats, control)
            bat["x"][:, :288] = 1.5
            bat["target"][:, :288] = 123.
            bat["masked"][:, :288] = True
            bat["observed"][:, :288] = True
            new = forward(model, bat)
            for a, b in zip(old, new):
                self.assertTrue(torch.equal(a, b))
            self.assertFalse(torch.equal(new[1], forward(base, bat)[1]))
            for key, value in losses(model, bat, full.stats, control).items():
                self.assertTrue(torch.equal(expected[key], value))
