# Supplementary TimeXer point adapter

Adapted from THUML's [Time-Series-Library MS forecasting path](https://github.com/thuml/Time-Series-Library/blob/9d582c598eada2c467e6aa311c0d276291f8e7a6/models/TimeXer.py)
at revision `9d582c598eada2c467e6aa311c0d276291f8e7a6`.
See [MIT terms](licenses/Time-Series-Library-MIT.txt). No external checkout is required.

Call `TimeXer(steps=2280, support=training_support)(x, metadata)` from
`architectures.timexer`. Supply chronological training-standardized histories
of shape [batch, steps, 3] in glucose, bolus, carbohydrate order and native
collated clinical metadata. The caller must enforce availability at the forecast
origin and supply training-only clinical support. Output is [batch, 24] in
standardized glucose units. The caller handles inverse scaling.

## Architecture and adaptations

- The upstream MS target moves from the last channel to the first. Split glucose
  into 95 nonoverlapping 24-slot patches, project without bias, add sinusoidal
  positions and append one learned global token. Require exact divisibility.
- Append visibility bits to each patch and each event history before projection.
  Replace hidden (-6), missing (-9) and nonfinite inputs with zero and clear
  their bits. The point adapter deliberately treats hidden and missing entries
  identically. It has no reconstruction task and receives no reason for absence.
  Observed numeric zeros retain their bits. Empty patches cannot act as
  attention keys but remain queries and occupy their original head positions.
  A changed empty query can affect its own flattened head contribution.
  PyTorch boolean key padding masks suppress keys in every layer, including
  during evaluation. No upstream attention mask handling is assumed.
- Project each entire event history with a shared inverted embedding and add
  learned channel identities. Append five clinical tokens using the same
  training-supported fallbacks as MatchedITransformer. Suppress empty event
  keys. Global and clinical keys remain available even for blank histories.
- Each layer uses full self-attention over glucose patches and global token.
  Only the global token then queries the seven exogenous tokens. Preserve
  residuals, post-attention LayerNorms, feed-forward residual normalization
  and final LayerNorm. PyTorch multi-head attention and pointwise linear
  layers replace the upstream attention wrappers and kernel-one convolutions.
  Use width 256, six layers, eight heads, GELU, feed-forward width 2048 and
  dropout 0.1 in the embeddings, attention and feed-forward blocks. Preserve
  the upstream flatten order with token index varying fastest within width.
  The 24-output linear layer omits upstream output dropout. This gives a
  deterministic readout for fixed features during training, matching the
  native and matched iTransformer heads. Applying dropout directly to the
  standardized forecasts would add a prediction-dependent penalty to the
  expected mean squared error.
- The adapter uses training scaling without per-window normalization. It takes
  no future inputs, time covariates or decoder arguments. It omits multi-target
  mode, reconstruction and alarm heads. The two parameter groups are
  `encoder_model` and `forecast_projector`. Defaults total 11,249,944 parameters,
  including clinical entries whose use depends on training support.

This is an adapted comparator with its own parameter count and initialization.
Upstream checkpoint compatibility and numerical parity are untested. Training,
selection and scoring integration are separate. Run synthetic checks with
`python -B -m unittest discover -s tests -p test_timexer.py -v`.
