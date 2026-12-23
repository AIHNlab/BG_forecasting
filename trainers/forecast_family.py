"""Fixed nine-contrast family for previously aggregated, paired forecast errors.

Each argument supplies one iterable of ParticipantStats covering all settings.
The caller freezes one prediction set per model and verifies split provenance
upstream. Never append training seeds as additional participants. No predictions
are loaded, scored or selected here.
"""
from trainers import paired_inference, paired_rmse


SETTINGS = (
    ("temporal", ("Ohio", "Tidepool_HCL150", "Tidepool_SAP100")),
    ("participant", ("T1DEXI", "AI4Food", "Glucobench_Colas", "Glucobench_Hall",
                     "Glucobench_Weinstock", "Shanghai_T2DM")),
    ("holdout", ("Glucobench_Broll", "Glucobench_Dubosson", "Shanghai_T1DM")),
)
COMPARATORS = ("matched", "lstm", "global_linear")


def _aligned(models):
    # Validate all four inputs before computing even the first contrast.
    expected = {(name, h) for _, names in SETTINGS for name in names
                for h in paired_rmse.HORIZONS}
    reference = None
    groups = []
    for model in models:
        rows = tuple(model)
        index = paired_rmse._index(rows)
        if {(name, h) for name, _, h in index} != expected:
            raise ValueError("Missing or unexpected cohort-horizon support")
        support = {key: value[:2] for key, value in index.items()}
        if reference is None:
            reference = support
        elif support != reference:
            raise ValueError("Participant horizons, origin counts or fingerprints differ")
        groups.append({setting: [r for r in rows if r.cohort in names]
                       for setting, names in SETTINGS})
    return groups


def forecast_family(primary, *, matched, lstm, global_linear,
                    bootstrap_draws=10000, sign_draws=49999, seed=42):
    """Return primary minus comparator RMSE with one Holm family over nine means.

    Means weight participants equally within cohorts, then cohorts equally
    within settings, then the three horizons equally. Bootstrap intervals are
    pointwise. Only the setting-level mean receives a two-sided sign-flip test,
    subject to the exchangeability assumptions in paired_inference. A singleton
    suppresses that test but occupies its planned slot at one in Holm.
    """
    primary_rows, *others = _aligned((primary, matched, lstm, global_linear))
    contrasts = []
    for setting, cohorts in SETTINGS:
        a = primary_rows[setting]
        for label, model in zip(COMPARATORS, others):
            b = model[setting]
            estimates = paired_rmse.compare(a, b, expected_cohorts=cohorts,
                                            draws=bootstrap_draws, seed=seed)
            test = paired_inference.sign_flip(a, b, expected_cohorts=cohorts,
                                              draws=sign_draws, seed=seed)
            mean = test["endpoints"]["mean"]
            inference = dict(method=test["method"], participants=test["participants"],
                             draws=test["draws"], p=mean["p"], mc_se=mean["mc_se"],
                             mc_se_bound=test["mc_se_bound"], mc_resolution=test["mc_resolution"])
            contrasts.append(dict(setting=setting, comparator=label, macro=estimates["macro"],
                                  cohorts=estimates["cohorts"], mean_test=inference))

    tests = [row["mean_test"] for row in contrasts]
    adjusted = paired_rmse.holm([1. if t["p"] is None else t["p"] for t in tests])
    for test, value in zip(tests, adjusted):
        test["p_holm"] = None if test["p"] is None else value
    return dict(contrast="primary - comparator", horizons_minutes=list(paired_rmse.HORIZONS),
                family_size=len(tests), adjustment="Holm", seed=int(seed),
                bootstrap_draws=int(bootstrap_draws), contrasts=contrasts)
