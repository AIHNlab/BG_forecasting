# Third-party software

## iTransformer

The inverted embedding and encoder implementation use code from the
[THUML iTransformer repository](https://github.com/thuml/iTransformer),
including components in `architectures/layers/Embed.py`,
`architectures/layers/Transformer_EncDec.py`,
`architectures/layers/SelfAttention_Family.py` and
`architectures/iTransformer.py`. Local adaptations include the clinical
tokens and forecasting tasks. See the [full MIT notice](licenses/iTransformer-MIT.txt).
The third-party terms apply to the corresponding code.

Copyright (c) 2022 THUML @ Tsinghua University

Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma and
Mingsheng Long. [iTransformer: Inverted Transformers Are Effective for Time
Series Forecasting](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html).
ICLR, 2024.

The notice was verified against [upstream revision c2426e6](https://github.com/thuml/iTransformer/blob/c2426e68ca13f74aaec08045c5c724d8ad328124/LICENSE).
The precise revision of the original import has not been established.

## Adaptations and optional attention implementations

The forecasting code in `architectures/iTransformerMasked.py` adapts the
embedding and encoder for channel and clinical tokens, patch masking and
task-specific projections. The comparator in `architectures/matched_itransformer.py`
uses this encoder with one token per channel and explicit visibility inputs.
Both use full attention. Other implementations remain in the shared source
file `architectures/layers/SelfAttention_Family.py`. Their presence in the
file does not indicate use in the reported models.

| Implementation named in the source | Upstream attribution | License copy |
|---|---|---|
| FlowAttention | [THUML Flowformer](https://github.com/thuml/Flowformer) | [MIT](licenses/iTransformer-MIT.txt), identical to the [Flowformer license](https://github.com/thuml/Flowformer/blob/main/LICENSE) |
| FlashAttention | [Shreyansh Singh, FlashAttention-PyTorch](https://github.com/shreyansh26/FlashAttention-PyTorch) | [MIT](licenses/FlashAttention-PyTorch-MIT.txt) |
| ProbAttention | [Informer2020](https://github.com/zhouhaoyi/Informer2020) | [Apache License 2.0](licenses/Informer2020-Apache-2.0.txt) |

The local attention file has been modified. Changes include a masking variant
and deferring the optional Reformer import. The source comments identify these
upstream projects. The exact versions used in the initial imports are unknown.

## Cosine schedule with warmup

`trainers/lr_schedule.py` contains `CosineAnnealingWarmupRestarts` from
[Naoki Katsura's scheduler](https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup/blob/master/cosine_annealing_warmup/scheduler.py).
The class matches the upstream class at Git blob
`789d255db38610cacdd6e4d9b0ff33855cf11936` after whitespace normalization.
The module's imports and documentation differ. The imported revision is
unknown. Retain the [MIT notice](licenses/katsura-MIT.txt).

## Optional evaluation libraries and model weights

The glucose grid adapter requires a separately supplied
[De Bois CG-EGA implementation](https://github.com/dotXem/CG-EGA/tree/d4a88987c1292e9b0b23d8d799be3e24f3070642).
It uses the published cells and reports conflicts at exact boundaries separately.
Chronos uses the separately obtained
[Chronos-T5-Base](https://huggingface.co/amazon/chronos-t5-base) model and
[Chronos](https://github.com/amazon-science/chronos-forecasting) library.
These files are not bundled here.

## TimeXer

The optional point adapter in `architectures/timexer.py` adapts the MS path of
[Time-Series-Library TimeXer](https://github.com/thuml/Time-Series-Library/blob/9d582c598eada2c467e6aa311c0d276291f8e7a6/models/TimeXer.py).
Copyright (c) 2021 THUML @ Tsinghua University.
Retain the [MIT license](licenses/Time-Series-Library-MIT.txt).
See [TIMEXER.md](TIMEXER.md) for the adaptations.
