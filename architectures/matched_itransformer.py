"""Opt-in inverted Transformer for native, training-standardized windows.

Each variate is one token. Relative to canonical iTransformer, the shared
projection also sees a visibility vector, channels carry learned identities,
and five clinical tokens participate in attention. Use training statistics
instead of per-window normalization. Read only the encoded glucose token,
returning 24 standardized point estimates. No patching, time covariates,
task tokens, auxiliary heads or decoder. See MATCHED_ITRANSFORMER.md.
"""
from types import SimpleNamespace

import torch
from torch import nn

from .iTransformerMasked import EncoderModel


class _HistoryEncoder(EncoderModel):
    def __init__(self, steps, support, width, layers, dropout):
        # Native embedding maps its entire time dimension through one shared
        # linear layer. Concatenate values and visibility along that dimension.
        super().__init__(SimpleNamespace(
            patch_size=2 * steps, n_features=3, d_model=width, e_layers=layers,
            embed="timeF", freq="h", dropout=dropout, include_metadata=True,
            channel_tokens=True, clinical_training_tokens=support, factor=1,
            n_heads=8, d_ff=2048, activation="gelu"))
        del self.positional_encoding
        for name in ("forecast_token", "hypoglycemia_token", "hyperglycemia_token"):
            del self.categorical_tokens[name]

    def forward(self, x, metadata):
        visible = torch.isfinite(x) & (x != -9) & (x != -6)
        history = torch.cat((x.masked_fill(~visible, 0.), visible.to(x.dtype)), dim=1)
        channels = self.embed(history, None) + self.channel_tokens.transpose(0, 1)
        clinical = self.embed_metadata(metadata, x.size(0))
        tokens = torch.cat((channels, clinical), dim=1)
        # Suppress empty channels as keys for every query. The clinical keys
        # remain available even for a completely missing history.
        empty = ~visible.any(dim=1)
        keys = nn.functional.pad(empty, (0, clinical.size(1)), value=False)
        encoded, _ = self.encoder(tokens, attn_mask=SimpleNamespace(mask=keys[:, None, None, :]))
        return encoded[:, 0]


class MatchedITransformer(nn.Module):
    """Call model(batch["x"], batch["metadata"]) without periodic reshaping."""

    def __init__(self, *, steps, support, width=256, layers=6, dropout=.1):
        super().__init__()
        if steps < 1 or width < 8 or width % 8 or layers < 1 or support is None:
            raise ValueError("Require positive history/depth, width divisible by eight and training support")
        self.steps = steps
        self.encoder_model = _HistoryEncoder(steps, support, width, layers, dropout)
        self.forecast_projector = nn.Linear(width, 24)

    def forward(self, x, metadata):
        if x.ndim != 3 or x.shape[1:] != (self.steps, 3) or not x.is_floating_point():
            raise ValueError("Expected floating [batch, history, 3] in CGM, bolus, carbohydrate order")
        return self.forecast_projector(self.encoder_model(x, metadata))
