"""Synthetic opportunity-pairing audit for the reference and sweep scorers."""
from dataclasses import replace
import unittest

import numpy as np

from trainers.alarm_reporting import alarm_report
from trainers.event_sweep import evaluate_sweep
from trainers.native_events import MINUTE, evaluate_events


def pair(a, b):
    key = ("X", "person", "visit")
    return alarm_report({key: a}, {key: b}, expected_cohorts={"X"}, draws=10)


class AlarmPairingTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(48, dtype=np.int64) * 5 * MINUTE
        self.y = np.full(48, 100.)
        self.p = np.zeros(48)

    def score(self, t=None, y=None, p=None, **policy):
        args = (self.t if t is None else t, self.y if y is None else y,
                self.p if p is None else p)
        policy.setdefault("direction", "low")
        sweep = dict(evaluate_sweep(*args, thresholds=[.25, .75], **policy))
        for cut, result in sweep.items():
            ref = evaluate_events(*args, threshold=cut, **policy)
            self.assertEqual(result, ref)
            self.assertEqual(result.reference_digest, ref.reference_digest)
            self.assertTrue(result.reference_digest)
            self.assertEqual(result.reference_digest, sweep[.25].reference_digest)
        return sweep[.25]

    def reject(self, a, b):
        self.assertNotEqual(a.reference_digest, b.reference_digest)
        with self.assertRaisesRegex(ValueError, "reference"):
            pair(a, b)

    def test_same_counts_different_opportunities(self):
        a = self.score()
        shifted = self.score(t=self.t + 1)
        changed = self.score(y=self.y + 1.)
        left, right = self.p.copy(), self.p.copy()
        left[2] = right[3] = np.nan
        for x, y in [(a, shifted), (a, changed), (self.score(p=left), self.score(p=right))]:
            self.assertEqual(x.summary(), y.summary())
            self.reject(x, y)

    def test_reference_includes_unscored_rows_and_policy(self):
        a = self.score()
        for policy in (dict(direction="high"), dict(cadence_minutes=15),
                       dict(strict=True), dict(sensitivity=True)):
            self.reject(a, self.score(**policy))
        self.y[-1] = np.nan
        invalid = self.score()
        self.reject(a, invalid)
        self.p[-1] = np.nan
        missing = self.score()
        self.assertEqual(invalid.summary(), missing.summary())
        self.reject(invalid, missing)
        self.t[-1] += 1
        self.reject(missing, self.score())

    def test_private_identity_allows_different_scores_and_cutoffs(self):
        a = self.score()
        b = evaluate_events(self.t.astype(">i8"), self.y.astype("f"), self.p + .8,
                            direction="low", threshold=.75)
        self.assertNotEqual(a.issued, b.issued)
        self.assertEqual(a.reference_digest, b.reference_digest)
        self.assertNotIn(a.reference_digest, repr(pair(a, b)))
        self.assertNotIn(a.reference_digest, repr(a))

    def test_missing_identity_fails_closed(self):
        a = self.score()
        old = replace(a, reference_digest="")
        for x, y in ((old, a), (a, old), (old, old)):
            with self.assertRaisesRegex(ValueError, "reference"):
                pair(x, y)


if __name__ == "__main__":
    unittest.main()
