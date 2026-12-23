import unittest

import numpy as np
import torch

from trainers.reconstruction import reconstruction_loss


class ReconstructionTests(unittest.TestCase):
    def test_convolution_across_patches_and_disjoint_runs(self):
        rng = np.random.default_rng(6)
        p = torch.tensor(rng.normal(size=(2, 72, 3)), requires_grad=True)
        target = torch.full_like(p, -.8)
        valid = torch.zeros_like(p, dtype=torch.bool)
        valid[:, [2, 4], 0] = True
        valid[:, [0, 23, 25, 38, 41, 70], 1:] = True
        target[valid] = 2.
        mask = torch.ones_like(valid)
        mask[:, 39] = False
        mask[0, :24, 2] = False
        mask[1, -11:] = False
        for radius in (0, 1, 6):
            kernel = np.exp(-.5 * (np.arange(-radius, radius+1) / 2.)**2)
            delta = (p - target).detach().numpy()
            numerator = 0.
            count = 0
            for i in range(len(p)):
                for j in range(3):
                    active = (mask[i, :, j] & valid[i, :, j]).numpy().copy()
                    if j:
                        for pos in np.flatnonzero(active):
                            for sign in (-1, 1):
                                for step in range(1, radius + 1):
                                    k = pos + sign * step
                                    if not 0 <= k < len(active) or not mask[i, k, j]:
                                        break
                                    active[k] = True
                    count += active.sum()
                    edges = np.diff(np.r_[0, active, 0])
                    for a, b in zip(*[np.flatnonzero(edges == x) for x in (1, -1)]):
                        errors = delta[i, a:b, j]
                        numerator += (np.square(np.convolve(errors, kernel)).sum()
                                      / np.dot(kernel, kernel) if j else np.square(errors).sum())
            full = reconstruction_loss(p, target, mask, valid, radius=radius)
            self.assertAlmostEqual(full.item(), numerator / count, places=10)
            cgm = reconstruction_loss(p, target, mask, valid, radius=radius, mode="cgm")
            gf, gc = [torch.autograd.grad(x, p)[0] for x in (full, cgm)]
            torch.testing.assert_close(gf[..., 0], gc[..., 0])
            self.assertEqual(gc[..., 1:].abs().sum(), 0)
            self.assertEqual(gf[~mask].abs().sum(), 0)

    def test_no_anchor_and_disabled_loss(self):
        pred = torch.ones((1, 24, 3), requires_grad=True)
        mask = pred.bool()
        valid = ~mask
        loss = reconstruction_loss(pred, pred.detach()*0, mask, valid)
        self.assertEqual(loss.item(), 0)
        loss = reconstruction_loss(pred, pred.detach()*0, mask, mask, mode="none")
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(pred.grad.abs().sum(), 0)

    def test_small_timing_error_cheaper_only_within_hidden_run(self):
        y = torch.zeros(1, 48, 3)
        y[:, 23, 1] = 1.
        mask = torch.ones_like(y, dtype=torch.bool)
        def energy(offset):
            return reconstruction_loss(y.roll(offset, 1), y, mask, y.bool())
        self.assertLess(energy(1), energy(5))
        mask[:, 24] = False
        self.assertEqual(energy(2), energy(10))
