"""Reference construction for one origin in one recording and partition.

No fitting or imputation of labels. Slice the source to the partition before
calling. The returned table is unscaled. NaN denotes unavailable information.
"""
import numpy as np
import pandas as pd


STEP = pd.Timedelta(minutes=5)


def history(frame, origin, *, cadence, steps, hidden=(), jitter_seconds=0):
    """Return input channels and provenance on an origin-anchored grid.

    hidden contains grid timestamps of deliberately masked CGM slots. Source
    values are binned only after checking measurement and availability time.
    Explicit availability timestamps must be known if the column is present.
    When no such column exists, measurement time is assumed.
    """
    if cadence not in (5, 15) or steps < 1 or not 0 <= jitter_seconds < 150:
        raise ValueError("Invalid cadence, history length or clock tolerance")
    origin = pd.Timestamp(origin)
    grid = pd.date_range(end=origin, periods=steps, freq=STEP)
    jitter = pd.Timedelta(seconds=jitter_seconds)
    timestamps = frame["timestamp"]
    available = frame.get("available_at", timestamps)
    visible = frame.loc[(timestamps <= origin) & (available <= origin)
                        & (timestamps > grid[0] - STEP)]
    result = pd.DataFrame(index=grid)
    result.index.name = "5minute_intervals_timestamp"

    # Use right-closed intervals for event totals. A quiet bin is unlabelled.
    for channel in ("bolus", "carbInput"):
        if channel not in visible:
            result[channel] = np.nan
            continue
        events = visible.loc[visible[channel].gt(0) & np.isfinite(visible[channel])]
        bins = origin - ((origin - events.timestamp) // STEP) * STEP
        result[channel] = events[channel].groupby(bins).sum(min_count=1)

    samples = visible.loc[visible.cbg.gt(0) & np.isfinite(visible.cbg),
                          ["timestamp", "cbg"]].drop_duplicates().copy()
    # Exact duplicate glucose observations count once. A conflict at the
    # same source time has no defensible value, even if one value is common.
    samples = samples.loc[~samples.timestamp.duplicated(keep=False)]
    native = pd.Timedelta(minutes=cadence)
    samples["slot"] = origin - ((origin - samples.timestamp + native / 2) // native) * native
    samples["offset"] = (samples.timestamp - samples.slot).abs()
    samples = samples.loc[samples.offset <= jitter].sort_values(["offset", "timestamp"])
    selected = samples.drop_duplicates("slot").set_index("slot").reindex(grid)
    if selected.timestamp.iloc[-1] != origin:
        raise ValueError("Forecast origin requires an available measured CGM value")
    result["measured"] = selected.cbg.notna()
    result["hidden"] = grid.isin(hidden)
    result["cbg"] = selected.cbg.mask(result.hidden)
    result["interpolated"] = False
    if cadence == 15:
        # Derive only the two internal grid slots. Never extrapolate, cross
        # a missing reading, or expose a deliberately hidden endpoint.
        times = selected.timestamp
        pairs = (times - times.shift(3) - native).abs().le(jitter)
        pairs &= result.cbg.notna() & result.cbg.shift(3).notna()
        for back in (1, 2):
            right = np.flatnonzero(pairs)
            inside = right - back
            inside = inside[~result.hidden.iloc[inside].to_numpy()]
            end = inside + back
            start = end - 3
            fraction = (grid[inside] - pd.DatetimeIndex(times.iloc[start])) / (
                pd.DatetimeIndex(times.iloc[end]) - pd.DatetimeIndex(times.iloc[start]))
            values = result.cbg.to_numpy()
            result.loc[grid[inside], "cbg"] = (
                values[start] + fraction * (values[end] - values[start]))
            result.loc[grid[inside], "interpolated"] = True
    return result
