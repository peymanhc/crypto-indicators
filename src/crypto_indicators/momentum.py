"""Momentum oscillators."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import as_series, check_period, recursive_average


def _ema(values: pd.Series, period: int) -> pd.Series:
    return recursive_average(values, period, 2.0 / (period + 1.0))


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative strength index with Wilder's smoothing, between 0 and 100."""
    period = check_period(period)
    change = as_series(close, "close").diff()
    gain = recursive_average(change.clip(lower=0.0), period, 1.0 / period)
    loss = recursive_average((-change).clip(lower=0.0), period, 1.0 / period)
    out = 100.0 - 100.0 / (1.0 + gain / loss.where(loss != 0))
    out = out.mask((loss == 0) & (gain > 0), 100.0).mask((loss == 0) & (gain == 0), 50.0)
    return out.where(gain.notna())


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> pd.DataFrame:
    """Stochastic oscillator: where the close sits in the recent high-low range (%K) and its average (%D)."""
    period, smooth_k, smooth_d = check_period(period), check_period(smooth_k, "smooth_k"), check_period(smooth_d, "smooth_d")
    high, low, close = as_series(high, "high"), as_series(low, "low"), as_series(close, "close")
    top = high.rolling(period, min_periods=period).max()
    bottom = low.rolling(period, min_periods=period).min()
    span = top - bottom
    k = (100.0 * (close - bottom) / span.where(span != 0)).rolling(smooth_k, min_periods=smooth_k).mean()
    return pd.DataFrame({"k": k, "d": k.rolling(smooth_d, min_periods=smooth_d).mean()})


def stoch_rsi(close: pd.Series, rsi_period: int = 14, stoch_period: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> pd.DataFrame:
    """Stochastic RSI: the stochastic formula applied to the RSI, scaled 0 to 100."""
    stoch_period = check_period(stoch_period, "stoch_period")
    r = rsi(close, rsi_period)
    top = r.rolling(stoch_period, min_periods=stoch_period).max()
    bottom = r.rolling(stoch_period, min_periods=stoch_period).min()
    span = top - bottom
    k = (100.0 * (r - bottom) / span.where(span != 0)).rolling(smooth_k, min_periods=smooth_k).mean()
    return pd.DataFrame({"k": k, "d": k.rolling(smooth_d, min_periods=smooth_d).mean()})


def cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, constant: float = 0.015) -> pd.Series:
    """Commodity channel index: typical price against its mean, scaled by the mean absolute deviation."""
    period = check_period(period)
    typical = (as_series(high, "high") + as_series(low, "low") + as_series(close, "close")) / 3.0
    mean = typical.rolling(period, min_periods=period).mean()
    deviation = typical.rolling(period, min_periods=period).apply(lambda w: float(np.abs(w - w.mean()).mean()), raw=True)
    return (typical - mean) / (constant * deviation.where(deviation != 0))


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Williams %R, between -100 (close at the window low) and 0 (close at the window high)."""
    period = check_period(period)
    top = as_series(high, "high").rolling(period, min_periods=period).max()
    bottom = as_series(low, "low").rolling(period, min_periods=period).min()
    span = top - bottom
    return -100.0 * (top - as_series(close, "close")) / span.where(span != 0)


def roc(values: pd.Series, period: int = 12) -> pd.Series:
    """Rate of change in percent over ``period`` bars."""
    period = check_period(period)
    values = as_series(values)
    prev = values.shift(period)
    return 100.0 * (values - prev) / prev.where(prev != 0)


def momentum(values: pd.Series, period: int = 10) -> pd.Series:
    """Price difference over ``period`` bars."""
    period = check_period(period)
    values = as_series(values)
    return values - values.shift(period)


def tsi(close: pd.Series, long: int = 25, short: int = 13) -> pd.Series:
    """True strength index: double-smoothed momentum over double-smoothed absolute momentum, -100 to 100."""
    long, short = check_period(long, "long"), check_period(short, "short")
    change = as_series(close, "close").diff()
    num = _ema(_ema(change, long), short)
    den = _ema(_ema(change.abs(), long), short)
    return 100.0 * num / den.where(den != 0)


def awesome_oscillator(high: pd.Series, low: pd.Series, fast: int = 5, slow: int = 34) -> pd.Series:
    """Awesome oscillator: fast minus slow simple average of the bar midpoint."""
    fast, slow = check_period(fast, "fast"), check_period(slow, "slow")
    if fast >= slow:
        raise ValueError("fast must be shorter than slow")
    mid = (as_series(high, "high") + as_series(low, "low")) / 2.0
    return mid.rolling(fast, min_periods=fast).mean() - mid.rolling(slow, min_periods=slow).mean()
