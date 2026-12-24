"""Controlled information restriction at fixed patch positions."""
import torch

DAY = 24 * 12


def visible_history(batch, steps):
    """Hide older inputs without shifting patch positions or redrawing masks.

    Native 15-minute readings align from the end of the grid. With a
    multiple of 24 slots, the first two values of this suffix may have
    used the glucose measurement just outside the allowed interval. Drop
    those interpolations. Preserve every sampled channel mask from the
    first patch containing measured glucose or a visible event onward.
    A hidden glucose value retains its measurement time. A hidden event
    must never announce its occurrence by activating an earlier patch.
    """
    x = batch["x"]
    if (x.ndim != 3 or x.size(2) != 3 or type(steps) is not int or
            steps < 24 or steps % 24 or steps >= x.size(1)):
        raise ValueError("Require a shorter history of complete 24-slot patches")
    imputed = batch["interpolated"]
    if imputed.shape != x.shape[:2] or imputed.dtype != torch.bool:
        raise ValueError("Require per-slot glucose interpolation indicators")
    observed = batch["observed"]
    if observed.shape != x.shape or observed.dtype != torch.bool:
        raise ValueError("Require aligned pre-mask observation flags")
    start = x.size(1) - steps
    result = x.clone()
    result[:, :start] = -9.
    suffix = result[:, start:]
    suffix.masked_fill_(~suffix.isfinite(), -9.)
    suffix[:, :2, 0].masked_fill_(imputed[:, start:start+2].to(x.device), -9.)

    # CGM availability is known even for a randomly masked measurement.
    # Event occurrence is private to the loss unless visible (including zero).
    measured = observed[:, start:, 0].to(x.device)
    events = suffix[:, :, 1:]
    visible = ((events != -9.) & (events != -6.)).any(dim=2)
    occupied = (measured | visible).unflatten(1, (-1, 24)).any(dim=2)
    inactive = occupied.cumsum(dim=1, dtype=torch.int32) == 0
    suffix.unflatten(1, (-1, 24)).masked_fill_(inactive[:, :, None, None], -9.)
    return result


def reconstruction_suffix(batch, prediction, steps):
    """Do not let older anchors or masked neighbours enter the objective."""
    arrays = (prediction, batch["target"], batch["masked"], batch["observed"])
    if type(steps) is not int or not 0 < steps < prediction.size(1) or steps % 24:
        raise ValueError("Invalid reconstruction suffix")
    pred, target, masked, valid = (x[:, -steps:] for x in arrays)
    # Intersect with existing masks so channel gaps and unavailable modalities
    # cannot be re-enabled, even within the first partially occupied patch.
    # Score from the first retained pre-mask reading or available event,
    # even when the encoder sees an entirely missing patch at that location.
    started = valid.any(dim=2).cumsum(dim=1, dtype=torch.int32) > 0
    masked = masked & started.unsqueeze(-1)
    return pred, target, masked, valid
