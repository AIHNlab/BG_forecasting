"""Generated validation aggregates only."""
from copy import deepcopy
import json
import unittest

import torch

from trainers.cycle_review import review_cycle
from trainers.native_metrics import Metrics
from trainers.native_run import Selection


NAMES = ("Ohio", "Tidepool_SAP100", "Tidepool_HCL150", "T1DEXI", "AI4Food",
         "Shanghai_T2DM", "Glucobench_Colas", "Glucobench_Hall", "Glucobench_Weinstock")
STEPS = [83129 * i for i in range(1, 20)] + [1662500]


def report(errors):
    metrics = Metrics()
    # Different support by cohort and horizon must not change macro weights.
    names = [*NAMES, "Ohio"]
    future = torch.full((10, 24), 100.)
    future[-1, 23] = float("nan")
    prediction = future.nan_to_num().clone()
    for i, name in enumerate(names):
        prediction[i, [5, 11, 23]] += torch.tensor(errors.get(name, errors["default"]))
    batch = dict(future=future, cohort=names, person=list(map(str, range(10))))
    metrics.add(batch, prediction, logits=(torch.zeros(10, 1), torch.zeros(10, 1)))
    return metrics.report(NAMES)


def histories():
    ordinary = report({"default": [20., 20., 20.]})
    low = report({"default": [8., 10., 12.], "Ohio": [17., 19., 21.]})
    base = report({"default": [10., 10., 10.]})
    full, cgm = [], []
    for i, step in enumerate(STEPS):
        for arm, source in ((full, low if i in (1, 4) else ordinary),
                            (cgm, base if i in (3, 19) else ordinary)):
            arm.append(dict(deepcopy(source), update=step, cycle_end=i == 19))
    return full, cgm


class CycleReviewTests(unittest.TestCase):
    def test_native_metrics_selection_and_influence(self):
        full, cgm = histories()
        full[1]["extra"] = "private-placeholder"
        original = deepcopy((full, cgm))
        result = review_cycle(full=full, cgm=cgm)
        self.assertEqual((full, cgm), original)
        self.assertNotIn("private-placeholder", json.dumps(result, allow_nan=False))
        self.assertEqual(result["minutes"], [30, 60, 120])
        self.assertEqual(result["support"]["Ohio"]["people"], [2, 2, 1])
        self.assertEqual([v["update"] for v in result["checks"]], STEPS)
        selected = result["selected"]
        for name, history in (("full", full), ("cgm", cgm)):
            selection = Selection()
            for row in history:
                selection.observe(row["score"], row["update"], cycle_end=row["cycle_end"],
                                  patience=1, min_delta=.05)
            self.assertEqual(selected[name]["update"], selection.best_update)
            self.assertEqual(result["end"][name]["update"], 1662500)
        self.assertEqual(selected["full"]["update"], 166258)
        self.assertEqual(selected["cgm"]["update"], 332516)
        diff = selected["full_minus_cgm"]
        self.assertEqual(diff["macro"], 1.)
        self.assertEqual(diff["rmse"], [-1., 1., 3.])
        self.assertEqual(diff["cohorts"]["Ohio"]["rmse"], [7., 9., 11.])
        self.assertEqual(diff["cohort_sign_counts"], dict(negative=0, zero=8, positive=1))
        self.assertEqual(diff["horizon_sign_counts"][0], dict(negative=8, zero=0, positive=1))
        self.assertEqual(diff["leave_one_cohort_out"]["Ohio"], dict(macro=0., change_from_all=-1.))
        self.assertEqual(diff["leave_one_cohort_out"]["AI4Food"]["macro"], 9/8)
        self.assertEqual(result["end"]["full_minus_cgm"]["macro"], 10.)

    def test_invalid_schedule_and_coverage(self):
        full, cgm = histories()
        for broken in (full[:-1], full + [full[-1]], full[::-1], full[:1] + full[:-1],
                       full[:-1] + [dict(full[-1], update=1662580)],
                       [dict(full[0], cycle_end=True)] + full[1:],
                       full[:-1] + [dict(full[-1], cycle_end=1)]):
            with self.assertRaises(ValueError):
                review_cycle(full=broken, cgm=cgm)
        for change in ("missing", "extra", "support", "invalid", "empty", "boolean"):
            broken = deepcopy(cgm)
            cohorts = broken[10]["cohorts"]
            item = cohorts["Ohio"]
            if change == "missing":
                del cohorts["Ohio"]
            elif change == "extra":
                cohorts["other"] = item
            elif change == "support":
                for row in broken:
                    row["cohorts"]["Ohio"]["windows"][0] += 1
            elif change == "invalid":
                item["people"][0] += 1
            elif change == "empty":
                item["windows"][0] = 0
            else:
                item["people"][0] = True
            with self.assertRaises(ValueError):
                review_cycle(full=full, cgm=broken)

    def test_reject_inconsistent_or_nonfinite_values_even_on_unselected_rows(self):
        full, cgm = histories()
        for change in (dict(score=19.), dict(rmse=[19., 20., 21.]), dict(score=True),
                       dict(score=float("nan")), dict(alarm_bce=None), dict(rmse=[20.])):
            with self.assertRaises(ValueError):
                review_cycle(full=[dict(full[0], **change)] + full[1:], cgm=cgm)
        for bad in ([], [20., 20.], [19., 20., 20.], [20., float("inf"), 20.],
                    [20., -1., 20.], [20., False, 20.]):
            broken = deepcopy(full)
            broken[0]["cohorts"]["Ohio"]["rmse"] = bad
            with self.assertRaises(ValueError):
                review_cycle(full=broken, cgm=cgm)
