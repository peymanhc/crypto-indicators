"""Shared helpers: validation and the recursive averages every indicator builds on."""
from __future__ import annotations

import numpy as np
import pandas as pd


def check_period(period: int, name: str = "period") -> int:
    if not isinstance(period, (int, np.integer)) or isinstance(period, bool) or period < 1:
        raise ValueError(f"{name} must be a positive integer, got {period!r}")
    return int(period)


def as_series(values: pd.Series, name: str = "values") -> pd.Series:
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(values).__name__}")
    return values.astype("float64")


def recursive_average(values: pd.Series, period: int, alpha: float) -> pd.Series:
    """Exponential average seeded with the simple mean of the first ``period`` valid values.

    ``y[t] = alpha * x[t] + (1 - alpha) * y[t-1]``. Output is NaN until ``period``
    valid observations exist, so a value never depends on data that was not yet
    available. A NaN after the seed carries the previous average forward.
    """
    x = values.to_numpy(dtype="float64")
    out = np.full(x.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if valid.size < period:
        return pd.Series(out, index=values.index)
    seed_at = valid[period - 1]
    prev = x[valid[:period]].mean()
    out[seed_at] = prev
    for i in range(seed_at + 1, x.size):
        if not np.isnan(x[i]):
            prev = alpha * x[i] + (1.0 - alpha) * prev
        out[i] = prev
    return pd.Series(out, index=values.index)
