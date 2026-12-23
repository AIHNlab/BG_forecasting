import unittest

import numpy as np
import pandas as pd

from trainers.linear_batches import glucose_batches
from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, Windows, TrainingStats


class LinearBatchTest(unittest.TestCase):
    def test_native_interpolation_and_missing_outcomes(self):
        for source, minutes in [('Ohio2018', 5), ('AI4Food', 15)]:
            r = Recording(source, 'p', 'v', None, Clinical(source))
            timestamps = pd.date_range('2023-01-01', periods=95, freq=f'{minutes}min')
            delta = np.arange(95) % 4 * 28
            times = timestamps + pd.to_timedelta(delta, unit='s')
            f = pd.DataFrame(dict(timestamp=times, cbg=100+np.sin(np.arange(95)))).drop([45, 69])
            a = Series(r, 'train', f, Settings())
            ds = Windows([a], TrainingStats([a]))
            self.assertGreater(len(ds), 5)
            n = 0
            for batch in glucose_batches(ds, 5):
                for x, y in zip(batch['x'],batch['future']):
                    ref = ds[n]
                    np.testing.assert_equal(x[:,0].numpy(), ref['x'][-24:,0])
                    np.testing.assert_equal(y.numpy(), ref['future'])
                    n += 1
            self.assertEqual(n, len(ds))
