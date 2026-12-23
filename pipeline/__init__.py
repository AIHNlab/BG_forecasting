"""Top-level ML pipeline: experiment setup, training, and evaluation.

Entry point is ``main(config)`` in ``pipeline.orchestrator``, which
loads data, trains a model, and runs evaluation based on the
``model_config.json`` experiment configuration.

Sub-modules:

- **orchestrator** — ``main()`` and ``init_experiment_directory()``.
- **training** — ``train_model()`` and ``train_model_glucobench()``.
- **evaluation** — ``evaluate_model()`` and ``evaluate_model_glucobench()``.
"""

import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from importlib import import_module

# Synthetic CPU checks must not load unrelated source readers.
_EXPORTS = {
    "main": "pipeline.orchestrator",
    "init_experiment_directory": "pipeline.orchestrator",
    "train_model": "pipeline.training",
    "create_temporal_split": "pipeline.training",
    "train_model_glucobench": "pipeline.training",
    "evaluate_model": "pipeline.evaluation",
    "evaluate_model_glucobench": "pipeline.evaluation",
    "plot_per_horizon": "pipeline.evaluation",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
