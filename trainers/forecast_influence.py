"""Descriptive sensitivity of fixed paired RMSE means to single omissions.

For frozen predictions call verified_forecasts_with_influence with the same
arguments as verified_forecasts. The original inference is unchanged. No
refitting, model selection, significance tests or intervals use the omissions.
"""
from collections import defaultdict
from fractions import Fraction

from trainers.forecast_family import COMPARATORS, SETTINGS, _aligned
from trainers.paired_rmse import HORIZONS, _index


def _summary(full, omissions):
    values = list(omissions)
    valid = [x for x in values if x is not None]
    return dict(omissions=len(values), defined=len(valid), undefined=len(values) - len(valid),
                minimum=float(min(valid)) if valid else None,
                maximum=float(max(valid)) if valid else None,
                sign_reversals=sum(x < 0 < full or full < 0 < x for x in valid),
                exact_zeros=valid.count(0))


def _contrast(left, right, cohorts, transfer):
    # As in paired_inference, classify signs exactly on the binary64 differences.
    cells = {(c, h): {} for c in cohorts for h in HORIZONS}
    for key, (_, _, rmse) in left.items():
        cohort, person, horizon = key
        cells[cohort, horizon][person] = Fraction(rmse - right[key][2])

    totals = defaultdict(Fraction)
    changes = defaultdict(Fraction)
    undefined = set()
    for (cohort, _), observed in cells.items():
        n = len(observed)
        subtotal = sum(observed.values())
        mean = subtotal / n
        totals[cohort] += mean
        if transfer:
            # Combine the changes across just this person's observed horizons.
            for person, value in observed.items():
                key = cohort, person
                if n == 1:
                    undefined.add(key)
                else:
                    changes[key] += (subtotal - value) / (n - 1) - mean

    total = sum(totals.values())
    full = total / len(cells)
    retained = (len(cohorts) - 1) * len(HORIZONS)
    reduced = ((total - part) / retained for part in totals.values())
    result = dict(full_mean=float(full), leave_one_cohort_out=_summary(full, reduced))
    if transfer:
        reduced = (None if key in undefined else (total + changes[key]) / len(cells)
                   for key in changes.keys() | undefined)
        result["leave_one_participant_out"] = _summary(full, reduced)
    return result


def forecast_influence(primary, *, matched, lstm, global_linear):
    """Use already authenticated ParticipantStats, with the forecast_family design.

    Average supported participants equally in each cohort-horizon, then give
    every retained cohort and horizon equal weight. For transfer (holdout),
    omit each cohort-specific participant across all horizons. Emptying a
    required cell makes that omission undefined. Only strictly opposite signs
    count as reversals, so a zero full mean has no reversals. Report ranges
    and counts over defined omissions only, without identifiers.
    """
    primary_rows, *others = _aligned((primary, matched, lstm, global_linear))
    contrasts = []
    for setting, cohorts in SETTINGS:
        left = _index(primary_rows[setting])
        for label, model in zip(COMPARATORS, others):
            detail = _contrast(left, _index(model[setting]), cohorts, setting == "holdout")
            contrasts.append(dict(setting=setting, comparator=label, **detail))
    return dict(contrast="primary - comparator", horizons_minutes=list(HORIZONS),
                family_size=len(contrasts), contrasts=contrasts)


def verified_forecasts_with_influence(*, test, holdout, **kwargs):
    """Verify both populations and all prediction receipts once, then supplement the report."""
    from trainers.verified_forecasts import verified_forecasts

    report = verified_forecasts(test=test, holdout=holdout, **kwargs)
    # verified_forecasts checks each tuple against independently recounted errors.
    rows = {arm: test.points[arm].participants + holdout.points[arm].participants
            for arm in ("primary", *COMPARATORS)}
    return dict(report, influence=forecast_influence(**rows))
