"""Data loading, preprocessing, scaling, and PyTorch dataset construction.

This package contains the full data pipeline:

- **DataHandler** — loads raw datasets via pluggable dataloaders, caches to
  pickle/CSV under ``standardized_datasets/``.
- **DataPrepper** — selects features/targets, scales values, handles missing
  data, and produces ``SequenceDataset`` instances ready for training.
- **SequenceDataset** — PyTorch ``Dataset`` that yields windowed
  (sequence, reconstruction_target, forecast_target) tuples with patch
  masking, covariate dropout, and missing-value sentinel handling.
- **Scaler** — wraps a scikit-learn scaler, fitted once on training data
  and persisted to disk for reproducible transforms.
"""

from importlib import import_module

# Synthetic CPU checks must not load unrelated source readers.
_EXPORTS = {
    "DataHandler": "data.handler",
    "CompactArrayEncoder": "data.handler",
    "DataPrepper": "data.prepper",
    "SequenceDataset": "data.dataset",
    "CustomDataset": "data.dataset",
    "EventBalancedSampler": "data.dataset",
    "Scaler": "data.scaler",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
