"""Descriptive first-cycle validation review of two native aggregate histories.

The caller authenticates arm labels, run identity and common validation inputs.
Aggregate counts cannot establish participant or origin identity. No file I/O,
checkpoint access, model execution or further stopping rule is involved.
"""
import math

import numpy as np


_COHORTS = (
    "AI4Food", "Glucobench_Colas", "Glucobench_Hall", "Glucobench_Weinstock",
    "Ohio", "Shanghai_T2DM", "T1DEXI", "Tidepool_HCL150", "Tidepool_SAP100",
)
_UPDATES = (*range(83_129, 1_662_500, 83_129), 1_662_500)


def _require(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent native first-cycle history")


def _number(x):
    return type(x) in (int, float) and 0 <= x <= float(np.finfo(float).max) and math.isfinite(x)


def _vector(x, n=3):
    _require(type(x) is list and len(x) == n and all(_number(v) for v in x))


def _validate(history, support):
    _require(type(history) in (list, tuple) and len(history) == len(_UPDATES))
    for step, row in zip(_UPDATES, history):
        _require(type(row) is dict and type(row.get("update")) is int and row["update"] == step
                 and row.get("cycle_end") is (step == _UPDATES[-1]))
        cohorts = row.get("cohorts")
        _require(type(cohorts) is dict and cohorts.keys() == set(_COHORTS))
        for name in _COHORTS:
            item = cohorts[name]
            _require(type(item) is dict)
            _vector(item.get("rmse"))
            _vector(item.get("mae"))
            counts = {}
            for key in ("people", "windows"):
                values = item.get(key)
                _require(type(values) is list and len(values) == 3
                         and all(type(n) is int and n > 0 for n in values))
                counts[key] = values.copy()
            _require(all(p <= w for p, w in zip(counts["people"], counts["windows"])))
            _require(support.setdefault(name, counts) == counts)
        # Native Metrics.report averages in sorted cohort order. Require
        # exact float replay even if an in-memory mapping was reordered.
        _vector(row.get("rmse"))
        _vector(row.get("alarm_bce"), 2)
        _require(_number(row.get("score")))
        with np.errstate(over="ignore"):
            means = np.mean([cohorts[k]["rmse"] for k in _COHORTS], axis=0)
            _require(np.array_equal(means, row["rmse"]) and float(means.mean()) == row["score"])


def _values(row):
    return dict(update=row["update"], macro=row["score"], rmse=row["rmse"].copy(),
                cohorts={k: row["cohorts"][k]["rmse"].copy() for k in _COHORTS})


def _counts(values):
    return dict(negative=int((values < 0).sum()), zero=int((values == 0).sum()),
                positive=int((values > 0).sum()))


def _contrast(full, cgm):
    a, b = _values(full), _values(cgm)
    delta = np.asarray(list(a["cohorts"].values()), dtype=float) - list(b["cohorts"].values())
    macro = a["macro"] - b["macro"]
    cohorts, omitted = {}, {}
    for i, name in enumerate(_COHORTS):
        cohorts[name] = dict(rmse=delta[i].tolist(), macro=float(delta[i].mean()))
        # Keep the same selected steps when omitting a cohort.
        reduced = float(np.delete(delta, i, axis=0).mean(axis=0).mean())
        omitted[name] = dict(macro=reduced, change_from_all=reduced - macro)
    difference = dict(macro=macro, rmse=(np.asarray(a["rmse"]) - b["rmse"]).tolist(),
                      cohorts=cohorts, cohort_sign_counts=_counts(delta.mean(axis=1)),
                      horizon_sign_counts=[_counts(v) for v in delta.T],
                      leave_one_cohort_out=omitted)
    return dict(full=a, cgm=b, full_minus_cgm=difference)


def review_cycle(*, full, cgm):
    """Compare full vs CGM-only reconstruction, both with native alarm losses.

    Supply the original two history lists. RMSE vectors follow minutes in
    mg/dL. Each selected step is the arm's earliest strict minimum. The end
    contrast and paired trajectory compare identical validation steps.
    Counts are per horizon and should not be summed across horizons.
    """
    support = {}
    _validate(full, support)
    _validate(cgm, support)
    # min retains the first exact tie, matching Selection.observe.
    selected = _contrast(min(full, key=lambda r: r["score"]),
                         min(cgm, key=lambda r: r["score"]))
    checks = [dict(update=a["update"], full=a["score"], cgm=b["score"],
                   full_minus_cgm=a["score"] - b["score"]) for a, b in zip(full, cgm)]
    return dict(minutes=[30, 60, 120], support=support, checks=checks,
                selected=selected, end=_contrast(full[-1], cgm[-1]))
