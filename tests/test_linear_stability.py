# Synthetic 15-minute interpolation regression.
import unittest

import numpy as np
import pandas as pd

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.native_linear import Linear


def fixture(role, shift_seconds=0):
    name = "AI4Food"
    record = Recording(name, role, "visit", None, Clinical(name))
    times = pd.date_range("2020-01-01", periods=400, freq="15min").to_numpy(copy=True)
    times[45] += np.timedelta64(shift_seconds, "s")
    rng = np.random.default_rng(1 if role == "train" else 0)
    frame = pd.DataFrame(dict(timestamp=times, cbg=rng.integers(80, 201, len(times))))
    return Series(record, role, frame, Settings())


class LinearStabilityTests(unittest.TestCase):
    def test_regular_training_then_one_second_validation_jitter(self):
        # The 5-minute interpolants of regular 15-minute samples are linear
        # combinations of measured samples up to float32 rounding.
        series = fixture("train")
        stats = TrainingStats([series])
        model = Linear(Windows([series], stats, augment=True), batch_size=64)
        for method in ("local", "global"):
            with self.subTest(method=method):
                reports = []
                for shift in (0, 1):
                    val = Windows([fixture("validation", shift)], stats)
                    reports.append(model.evaluate(val, batch_size=47)[method])
                base, shifted = reports
                self.assertEqual(base["cohorts"]["AI4Food"]["windows"], [391, 389, 385])
                self.assertEqual(shifted["cohorts"]["AI4Food"]["windows"],
                                 base["cohorts"]["AI4Food"]["windows"])
                # A single one-second timestamp perturbation preserves every
                # target and should have a negligible effect at every horizon.
                np.testing.assert_allclose(shifted["rmse"], base["rmse"], rtol=0, atol=0.01)


if __name__ == "__main__":
    unittest.main()
