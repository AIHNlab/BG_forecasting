# Matched inverted Transformer

To run the module directly, use a native training dataset and a collated
batch on the same device as the model.

```python
from architectures.matched_itransformer import MatchedITransformer

model = MatchedITransformer(steps=train.cfg.steps, support=train.stats.support)
prediction = model(batch["x"], batch["metadata"])
```

Pass the original floating history in CGM, bolus, carbohydrate order.
The output has shape [batch, 24] in training-standardized CGM units. Use
the same finite-target forecast MSE and inverse scaling as native training.
The native trainer's patch reshape and four-output loss are incompatible
with this direct point-forecast interface. Keep preprocessing, eligible
windows, split, schedule and validation scoring fixed. Specify augmentation
separately because the model never samples masks internally.

## Architecture and scope

The iTransformer mechanism is a shared whole-history linear projection
followed by self-attention across variates. Time order is encoded by
projection columns. There is no token position encoding or causal ordering
between channels. The following choices adapt the canonical model.

- Use training-set scaling only. There is no per-window centering, rescaling
  or batch normalization. Encoder LayerNorm operates within each token.
- Concatenate each standardized series with its binary visibility vector
  before the shared projection. Replace nonfinite values and reserved
  native sentinels (-9 missing, -6 hidden) with zero and set visibility to
  zero. Visible interpolated values remain inputs. A measured standardized
  zero stays distinguishable from a missing value. Hide fully absent channels
  as attention keys. A missing first value leaves later readings usable.
- Add native learned channel identities and append diagnosis, sex, insulin
  treatment, age and BMI using the native training-support fallback rules.
  This gives three history tokens and five clinical tokens. No calendar
  covariates are provided.
- Project only the encoded CGM token to 24 future values. There are no
  auxiliary reconstruction, alarm or uncertainty heads. A comparison with
  the full native model therefore changes both tokenization and objectives.

## Parameter budget

For 2,280 steps, width 256, six layers, eight heads, feed-forward width
2,048, GELU and dropout 0.1, the trainable counts are

| Component | Parameters |
|---|---:|
| Shared projection from 4,560 entries | 1,167,616 |
| Native Transformer stack and final LayerNorm | 7,890,944 |
| Channel identities | 768 |
| Categorical and numerical clinical embeddings | 6,400 |
| CGM readout | 6,168 |
| Total | 9,071,896 |

The corresponding native point-forecast model has 7,918,642 parameters and
7,918,130 trainable after freezing the two sentinel vectors. The inverted
baseline matches encoder dimensions and has 14.6% more trainable parameters.
The count includes registered clinical embeddings even when a training
cohort lacks a category.
