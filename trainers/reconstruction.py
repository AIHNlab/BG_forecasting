"""Timing-tolerant reconstruction for sparse recorded events."""
import math

import torch


def _event_support(anchors, masked, radius):
    # Dilation may cross an adjacent hidden patch but never a visible gap.
    active = anchors & masked
    for _ in range(radius):
        grown = active.clone()
        grown[:, 1:] |= active[:, :-1]
        grown[:, :-1] |= active[:, 1:]
        active = grown & masked
    return active


def _energy(errors, active, radius, sigma):
    """Full convolution energy per run via a banded quadratic form.

    For lag d, each pair has coefficient twice the kernel autocorrelation
    divided by kernel energy. Gap counts prevent cross-run cancellation.
    No padding bookkeeping or Python loops over examples/anchors.
    """
    x = torch.where(active, errors, 0.)
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    run = (~active).cumsum(dim=1)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-.5 * (t / sigma).square())
    norm = kernel.square().sum()
    total = x.square().sum()
    for lag in range(1, min(2 * radius + 1, x.size(1))):
        same = run[:, lag:] == run[:, :-lag]
        cross = x[:, lag:] * x[:, :-lag] * same
        total = total + 2 * (kernel[lag:] @ kernel[:-lag]) / norm * cross.sum()
    return total.clamp_min(0)


def reconstruction_loss(pred, target, masked, valid, *, mode="full", radius=6, sigma=2.):
    """[batch, time, (CGM, bolus, carbs)] in standardized units.

    Blanks have the standardized value of physical zero. Only a recorded
    masked event can activate a local comparison. Count support before
    choosing ablation so glucose gradients retain the same coefficient.
    """
    if pred.ndim != 3 or pred.shape[-1] != 3 or any(
            x.shape != pred.shape for x in (masked, valid, target)):
        raise ValueError("Expected matching [B,T,3] tensors")
    if masked.dtype != torch.bool or valid.dtype != torch.bool:
        raise TypeError("Expected boolean masks")
    if mode not in {"full", "cgm", "none"} or radius < 0 or not 0 < sigma < math.inf:
        raise ValueError("Invalid reconstruction settings")
    if mode == "none":
        return pred[:, :0].sum()
    glucose = masked[..., 0] & valid[..., 0]
    events = _event_support(valid[..., 1:], masked[..., 1:], radius)
    delta = pred - target
    numerator = torch.where(glucose, delta[..., 0], 0.).square().sum()
    if mode == "full":
        numerator = numerator + _energy(delta[..., 1:], events, radius, sigma)
    return numerator / (glucose.sum() + events.sum()).clamp_min(1)
