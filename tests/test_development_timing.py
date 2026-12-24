import unittest
from unittest.mock import patch
import numpy as np

from trainers.native_pilot import synthetic
from trainers.development_timing import development_timing, timing_validation


class DevelopmentTimingTests(unittest.TestCase):
    def test_subset_does_not_mutate_validation(self):
        train, val = synthetic(count=128)
        origins = val.series[0].origins.copy()
        a, b = timing_validation(val), timing_validation(val)
        self.assertEqual(len(a), 16)
        self.assertIs(a.stats, train.stats)
        self.assertTrue(np.isin(a.series[0].origins, origins).all())
        np.testing.assert_array_equal(a.series[0].origins, b.series[0].origins)
        np.testing.assert_array_equal(origins, val.series[0].origins)
        with self.assertRaises(ValueError):
            timing_validation(train)

    def test_reject_test_inputs_before_benchmark(self):
        with patch("trainers.development_timing.benchmark") as runner:
            with self.assertRaises(ValueError):
                development_timing(dict(train=None, validation=None, test=None), "digest", ".")
            runner.assert_not_called()
