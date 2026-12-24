"""Historical point forecasts adapted from THUML Time-Series-Library TimeXer MS.

Copyright (c) 2021 THUML @ Tsinghua University. See TIMEXER.md and
licenses/Time-Series-Library-MIT.txt for provenance and terms.
"""
from types import SimpleNamespace

import torch
from torch import nn

from .iTransformerMasked import EncoderModel, PositionalEncoding


class _Layer(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(width, 8, dropout=dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, 8, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.Linear(width, 2048), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2048, width), nn.Dropout(dropout))

    def forward(self, tokens, cross, empty, absent):
        update, _ = self.self_attention(tokens, tokens, tokens, key_padding_mask=empty,
                                        need_weights=False)
        tokens = self.norm1(tokens + self.dropout(update))
        global_token = tokens[:, -1:]
        update, _ = self.cross_attention(global_token, cross, cross, key_padding_mask=absent,
                                         need_weights=False)
        global_token = self.norm2(global_token + self.dropout(update))
        tokens = torch.cat((tokens[:, :-1], global_token), dim=1)
        return self.norm3(tokens + self.ff(tokens))


class _Encoder(EncoderModel):
    def __init__(self, steps, support, width, layers, dropout, patch):
        # Reuse the native clinical lookup and inverted embedding for two events.
        # Construct zero native attention layers and replace the empty stack.
        super().__init__(SimpleNamespace(
            patch_size=2 * steps, n_features=2, d_model=width, e_layers=0,
            embed="timeF", freq="h", dropout=dropout, include_metadata=True,
            channel_tokens=True, clinical_training_tokens=support))
        for name in ("forecast_token", "hypoglycemia_token", "hyperglycemia_token"):
            del self.categorical_tokens[name]
        self.patch = patch
        self.patch_projection = nn.Linear(2 * patch, width, bias=False)
        self.positional_encoding = PositionalEncoding(width, steps // patch)
        self.global_token = nn.Parameter(torch.randn(1, 1, width))
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(_Layer(width, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def forward(self, x, metadata):
        visible = torch.isfinite(x) & (x != -9) & (x != -6)
        values = x.masked_fill(~visible, 0.)
        glucose = values[:, :, 0].reshape(len(x), -1, self.patch)
        seen = visible[:, :, 0].reshape_as(glucose)
        patches = self.patch_projection(torch.cat((glucose, seen.to(x.dtype)), dim=-1))
        tokens = torch.cat((self.positional_encoding(patches),
                            self.global_token.expand(len(x), -1, -1)), dim=1)
        tokens = self.dropout(tokens)
        events = torch.cat((values[:, :, 1:], visible[:, :, 1:].to(x.dtype)), dim=1)
        channels = self.embed(events, None) + self.channel_tokens.transpose(0, 1)
        clinical = self.embed_metadata(metadata, len(x))
        cross = torch.cat((channels, clinical), dim=1)
        # Keep the global and clinical keys even for entirely blank histories.
        empty = nn.functional.pad(~seen.any(-1), (0, 1), value=False)
        absent = nn.functional.pad(~visible[:, :, 1:].any(1), (0, clinical.size(1)), value=False)
        for layer in self.encoder:
            tokens = layer(tokens, cross, empty, absent)
        return self.norm(tokens)


class TimeXer(nn.Module):
    """Map standardized historical CGM, bolus and carbohydrate to 24 CGM points."""

    def __init__(self, *, steps, support, width=256, layers=6, dropout=.1, patch=24):
        super().__init__()
        if (any(type(v) is not int or v <= 0 for v in (steps, width, layers, patch))
                or steps % patch or width % 8 or support is None):
            raise ValueError("Require complete patches, eight heads, depth and clinical support")
        self.steps = steps
        self.encoder_model = _Encoder(steps, support, width, layers, dropout, patch)
        self.forecast_projector = nn.Sequential(
            nn.Flatten(1), nn.Linear(width * (steps // patch + 1), 24))

    def forward(self, x, metadata):
        if x.ndim != 3 or x.shape[1:] != (self.steps, 3) or not x.is_floating_point():
            raise ValueError("Expected floating [batch, history, 3] in CGM, bolus, carbohydrate order")
        # Upstream MS flattens [width, patches + global] with token index fastest.
        return self.forecast_projector(self.encoder_model(x, metadata).transpose(1, 2))
