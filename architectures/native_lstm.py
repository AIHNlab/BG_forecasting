"""Forecast-only TidepoolLSTM on the causal native window representation.

Defaults follow the 12 matching BestHpLstm evaluation configurations
reported by the manager. The historical training invocation is unverified.
The legacy pipeline passed feature_window=96 as sequence_length, then
removed the 24 forecast rows (pipeline/orchestrator.py:95 and
data/dataset.py:174,235-239). Native x already ends at the forecast origin,
so take 72 history rows directly. Other sweep lengths imply 24 or 48 rows.
"""

from .lstms import TidepoolLSTM


class NativeLSTM(TidepoolLSTM):
    """Call model(batch["x"]) for [batch, 24] standardized CGM predictions.

    Supply native Windows history in chronological CGM, bolus, carbInput order.
    Windows constructs the as-of history, including delayed-event availability.
    Preserve native -9 (absent/withheld) and -6 (hidden) codes as scalar inputs
    to the three-feature LSTM. Never use reconstruction targets, future values
    or clinical metadata. No additional smoothing, imputation or normalization.

    For the evaluation reference use Settings(mask_probability=0.) before
    making windows, with augment=True on training for UniformWindowSampler.
    This preserves the draw stream without introducing hidden patches.
    The reported batch size 32 and learning rate .001 are trainer settings.

    Set history_steps=None to use all supplied history. Record this choice in
    the training plan since input duration cannot be inferred from weights.
    As in TidepoolLSTM, training BatchNorm requires at least two examples.
    """

    def __init__(self, *, history_steps=72, hidden_dim=256, lstm_layers=3, first_dense_dim=512):
        sizes = (hidden_dim, lstm_layers, first_dense_dim)
        if any(type(n) is not int or n < 1 for n in sizes) or first_dense_dim < 4:
            raise ValueError("Require positive integer dimensions and first_dense_dim >= 4")
        if history_steps is not None and (type(history_steps) is not int or history_steps < 1):
            raise ValueError("history_steps must be a positive integer or None")
        super().__init__(dict(n_features=3, forecast_steps=24, hidden_dim=hidden_dim,
                              lstm_layers=lstm_layers, first_dense_dim=first_dense_dim))
        self.history_steps = history_steps

    def forward(self, x):
        if x.ndim != 3 or x.size(2) != 3 or not x.is_floating_point():
            raise ValueError("Expected floating native history [batch, time, 3]")
        if x.size(1) < (self.history_steps or 1):
            raise ValueError("Native history shorter than requested LSTM context")
        if self.history_steps is not None:
            x = x[:, -self.history_steps:, :]
        return super().forward(x)
