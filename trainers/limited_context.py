"""Controlled information restriction at fixed patch positions."""
import torch

DAY = 24 * 12


def visible_history(batch, steps):
    """Hide older inputs while leaving channel positions and suffix masks fixed.

    Native 15-minute readings align from the end of the grid. With a
    multiple of 24 slots, the first two values of this suffix may have
    used the glucose measurement just outside the allowed interval. Drop
    those interpolations. Genuine readings, random masks and 5-minute
    observations inside the interval are unchanged.
    """
    x = batch["x"]
    if (x.ndim != 3 or x.size(2) != 3 or type(steps) is not int or
            steps < 24 or steps % 24 or steps >= x.size(1)):
        raise ValueError("Require a shorter history of complete 24-slot patches")
    imputed = batch["interpolated"]
    if imputed.shape != x.shape[:2] or imputed.dtype != torch.bool:
        raise ValueError("Require per-slot glucose interpolation indicators")
    start = x.size(1) - steps
    result = x.clone()
    result[:, :start] = -9.
    boundary = result[:, start:start+2, 0]
    boundary.masked_fill_(imputed[:, start:start+2].to(x.device), -9.)
    return result


def reconstruction_suffix(batch, prediction, steps):
    """Do not let older anchors or masked neighbours enter the objective."""
    arrays = (prediction, batch["target"], batch["masked"], batch["observed"])
    if type(steps) is not int or not 0 < steps < prediction.size(1) or steps % 24:
        raise ValueError("Invalid reconstruction suffix")
    return tuple(x[:, -steps:] for x in arrays)
