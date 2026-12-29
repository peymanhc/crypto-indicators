"""Volume indicators."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import as_series, check_period, recursive_average


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-balance volume: running total of volume signed by the direction of the close."""
    close, volume = as_series(close, "close"), as_series(volume, "volume")
    sign = np.sign(close.diff()).fillna(0.0)
    return (sign * volume).cumsum()


def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, anchor: str | None = "D") -> pd.Series:
    """Volume weighted average price of the typical price.

    ``anchor`` is a pandas offset alias ("D" restarts every UTC day and needs a
    DatetimeIndex). ``None`` accumulates from the first row.
    """
    typical = (as_series(high, "high") + as_series(low, "low") + as_series(close, "close")) / 3.0
    volume = as_series(volume, "volume")
    pv = typical * volume
    if anchor is None:
        num, den = pv.cumsum(), volume.cumsum()
    else:
        if not isinstance(close.index, pd.DatetimeIndex):
            raise TypeError("an anchored VWAP needs a DatetimeIndex; pass anchor=None to accumulate from the start")
        index = close.index.tz_convert("UTC").tz_localize(None) if close.index.tz is not None else close.index
        key = index.to_period(anchor)
        num, den = pv.groupby(key).cumsum(), volume.groupby(key).cumsum()
    return num / den.where(den != 0)


def mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    """Money flow index: an RSI of typical price weighted by volume, between 0 and 100."""
    period = check_period(period)
    typical = (as_series(high, "high") + as_series(low, "low") + as_series(close, "close")) / 3.0
    flow = typical * as_series(volume, "volume")
    change = typical.diff()
    pos = flow.where(change > 0, 0.0).where(change.notna()).rolling(period, min_periods=period).sum()
    neg = flow.where(change < 0, 0.0).where(change.notna()).rolling(period, min_periods=period).sum()
    out = 100.0 - 100.0 / (1.0 + pos / neg.where(neg != 0))
    return out.mask((neg == 0) & (pos > 0), 100.0).mask((neg == 0) & (pos == 0), 50.0)


def _money_flow_volume(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    high, low, close = as_series(high, "high"), as_series(low, "low"), as_series(close, "close")
    span = high - low
    multiplier = (((close - low) - (high - close)) / span.where(span != 0)).fillna(0.0)
    return multiplier * as_series(volume, "volume")


def ad_line(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    """Accumulation/distribution line: running total of money flow volume."""
    return _money_flow_volume(high, low, close, volume).cumsum()


def cmf(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    """Chaikin money flow: money flow volume over total volume for the window, -1 to 1."""
    period = check_period(period)
    total = as_series(volume, "volume").rolling(period, min_periods=period).sum()
    return _money_flow_volume(high, low, close, volume).rolling(period, min_periods=period).sum() / total.where(total != 0)


def force_index(close: pd.Series, volume: pd.Series, period: int = 13) -> pd.Series:
    """Elder's force index: EMA of price change times volume."""
    period = check_period(period)
    raw = as_series(close, "close").diff() * as_series(volume, "volume")
    return recursive_average(raw, period, 2.0 / (period + 1.0))
