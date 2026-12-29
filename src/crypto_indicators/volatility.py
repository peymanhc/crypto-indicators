"""Volatility and channel indicators."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import as_series, check_period, recursive_average


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True range: the largest of high-low, |high-previous close| and |low-previous close|."""
    high, low, close = as_series(high, "high"), as_series(low, "low"), as_series(close, "close")
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.where(high.notna() & low.notna())


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average true range with Wilder's smoothing."""
    period = check_period(period)
    return recursive_average(true_range(high, low, close), period, 1.0 / period)


def natr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Normalised ATR: ATR as a percentage of the close."""
    close = as_series(close, "close")
    return 100.0 * atr(high, low, close, period) / close.where(close != 0)


def bollinger_bands(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands with the population standard deviation, plus %B and bandwidth."""
    period = check_period(period)
    close = as_series(close, "close")
    mid = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper, lower = mid + num_std * std, mid - num_std * std
    width = upper - lower
    return pd.DataFrame({"middle": mid, "upper": upper, "lower": lower, "percent_b": (close - lower) / width.where(width != 0), "bandwidth": width / mid.where(mid != 0)})


def keltner_channels(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, atr_period: int = 10, multiplier: float = 2.0) -> pd.DataFrame:
    """Keltner Channels: an EMA of the close with bands ``multiplier`` ATRs away."""
    period = check_period(period)
    close = as_series(close, "close")
    mid = recursive_average(close, period, 2.0 / (period + 1.0))
    band = multiplier * atr(high, low, close, atr_period)
    return pd.DataFrame({"middle": mid, "upper": mid + band, "lower": mid - band})


def donchian_channels(high: pd.Series, low: pd.Series, period: int = 20) -> pd.DataFrame:
    """Donchian Channels: highest high and lowest low of the last ``period`` bars (current bar included)."""
    period = check_period(period)
    upper = as_series(high, "high").rolling(period, min_periods=period).max()
    lower = as_series(low, "low").rolling(period, min_periods=period).min()
    return pd.DataFrame({"upper": upper, "lower": lower, "middle": (upper + lower) / 2.0})


def historical_volatility(close: pd.Series, period: int = 30, periods_per_year: float = 365.0) -> pd.Series:
    """Annualised standard deviation of log returns. Crypto trades every day, hence 365."""
    period = check_period(period)
    if period < 2:
        raise ValueError("period must be at least 2")
    close = as_series(close, "close")
    returns = np.log(close / close.shift(1))
    return returns.rolling(period, min_periods=period).std(ddof=1) * np.sqrt(periods_per_year)


def zscore(values: pd.Series, period: int = 20) -> pd.Series:
    """Distance from the rolling mean in rolling (population) standard deviations."""
    period = check_period(period)
    values = as_series(values)
    std = values.rolling(period, min_periods=period).std(ddof=0)
    return (values - values.rolling(period, min_periods=period).mean()) / std.where(std != 0)
