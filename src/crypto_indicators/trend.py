"""Moving averages and trend indicators."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import as_series, check_period, recursive_average
from .volatility import atr, true_range


def sma(values: pd.Series, period: int = 20) -> pd.Series:
    """Simple moving average: the mean of the last ``period`` values."""
    period = check_period(period)
    return as_series(values).rolling(period, min_periods=period).mean()


def ema(values: pd.Series, period: int = 20) -> pd.Series:
    """Exponential moving average with ``alpha = 2 / (period + 1)``, seeded with the SMA."""
    period = check_period(period)
    return recursive_average(as_series(values), period, 2.0 / (period + 1.0))


def rma(values: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed moving average: ``alpha = 1 / period``, seeded with the SMA."""
    period = check_period(period)
    return recursive_average(as_series(values), period, 1.0 / period)


def wma(values: pd.Series, period: int = 20) -> pd.Series:
    """Linearly weighted moving average; the newest value has weight ``period``."""
    period = check_period(period)
    weights = np.arange(1, period + 1, dtype="float64")
    total = weights.sum()
    return as_series(values).rolling(period, min_periods=period).apply(lambda w: float(np.dot(w, weights) / total), raw=True)


def hma(values: pd.Series, period: int = 20) -> pd.Series:
    """Hull moving average: ``WMA(2 * WMA(n / 2) - WMA(n), sqrt(n))``."""
    period = check_period(period)
    if period < 2:
        raise ValueError("period must be at least 2 for the Hull moving average")
    half, root = max(period // 2, 1), max(round(float(np.sqrt(period))), 1)
    return wma(2.0 * wma(values, half) - wma(values, period), root)


def dema(values: pd.Series, period: int = 20) -> pd.Series:
    """Double exponential moving average: ``2 * EMA - EMA(EMA)``."""
    first = ema(values, period)
    return 2.0 * first - ema(first, period)


def tema(values: pd.Series, period: int = 20) -> pd.Series:
    """Triple exponential moving average: ``3 * EMA1 - 3 * EMA2 + EMA3``."""
    first = ema(values, period)
    second = ema(first, period)
    return 3.0 * first - 3.0 * second + ema(second, period)


def vwma(close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    """Volume weighted moving average: ``sum(close * volume) / sum(volume)`` over the window."""
    period = check_period(period)
    close, volume = as_series(close, "close"), as_series(volume, "volume")
    num = (close * volume).rolling(period, min_periods=period).sum()
    den = volume.rolling(period, min_periods=period).sum()
    return num / den.where(den != 0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line (fast EMA minus slow EMA), its signal line and the histogram."""
    fast, slow, signal = check_period(fast, "fast"), check_period(slow, "slow"), check_period(signal, "signal")
    if fast >= slow:
        raise ValueError("fast must be shorter than slow")
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "histogram": line - sig})


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """Average directional index with the +DI and -DI lines (Wilder)."""
    period = check_period(period)
    high, low, close = as_series(high, "high"), as_series(low, "low"), as_series(close, "close")
    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    tr = rma(true_range(high, low, close).where(up.notna()), period)
    plus_di = 100.0 * rma(plus_dm, period) / tr.where(tr != 0)
    minus_di = 100.0 * rma(minus_dm, period) / tr.where(tr != 0)
    total = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / total.where(total != 0)
    return pd.DataFrame({"adx": rma(dx, period), "plus_di": plus_di, "minus_di": minus_di})


def aroon(high: pd.Series, low: pd.Series, period: int = 25) -> pd.DataFrame:
    """Aroon up, down and oscillator from the bars since the window's high and low."""
    period = check_period(period)
    high, low = as_series(high, "high"), as_series(low, "low")
    since_high = high.rolling(period + 1, min_periods=period + 1).apply(lambda w: period - int(np.argmax(w[::-1])), raw=True)
    since_low = low.rolling(period + 1, min_periods=period + 1).apply(lambda w: period - int(np.argmin(w[::-1])), raw=True)
    up, down = 100.0 * since_high / period, 100.0 * since_low / period
    return pd.DataFrame({"aroon_up": up, "aroon_down": down, "aroon_oscillator": up - down})


def supertrend(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Supertrend line and direction (1 = uptrend, -1 = downtrend)."""
    period = check_period(period)
    if multiplier <= 0:
        raise ValueError("multiplier must be positive")
    high, low, close = as_series(high, "high"), as_series(low, "low"), as_series(close, "close")
    mid = (high + low) / 2.0
    band = multiplier * atr(high, low, close, period)
    upper, lower, c = (mid + band).to_numpy(), (mid - band).to_numpy(), close.to_numpy()
    n = c.size
    line, direction = np.full(n, np.nan), np.full(n, np.nan)
    f_up = f_lo = np.nan
    trend = 1
    for i in range(n):
        if np.isnan(upper[i]):
            continue
        if np.isnan(f_up):
            f_up, f_lo = upper[i], lower[i]
            trend = 1 if c[i] >= mid.iloc[i] else -1
        else:
            f_up = upper[i] if (upper[i] < f_up or c[i - 1] > f_up) else f_up
            f_lo = lower[i] if (lower[i] > f_lo or c[i - 1] < f_lo) else f_lo
            if trend == 1 and c[i] < f_lo:
                trend = -1
            elif trend == -1 and c[i] > f_up:
                trend = 1
        line[i] = f_lo if trend == 1 else f_up
        direction[i] = trend
    return pd.DataFrame({"supertrend": line, "direction": direction}, index=close.index)


def parabolic_sar(high: pd.Series, low: pd.Series, step: float = 0.02, max_step: float = 0.2) -> pd.DataFrame:
    """Parabolic stop and reverse with the trend direction (1 = long, -1 = short)."""
    if not 0 < step <= max_step:
        raise ValueError("step must be positive and no larger than max_step")
    high, low = as_series(high, "high"), as_series(low, "low")
    h, lo = high.to_numpy(), low.to_numpy()
    n = h.size
    sar, direction = np.full(n, np.nan), np.full(n, np.nan)
    if n < 2:
        return pd.DataFrame({"sar": sar, "direction": direction}, index=high.index)
    long = h[1] + lo[1] >= h[0] + lo[0]
    sar[1] = min(lo[0], lo[1]) if long else max(h[0], h[1])
    extreme = max(h[0], h[1]) if long else min(lo[0], lo[1])
    accel = step
    direction[1] = 1 if long else -1
    for i in range(2, n):
        nxt = sar[i - 1] + accel * (extreme - sar[i - 1])
        if long:
            nxt = min(nxt, lo[i - 1], lo[i - 2])
            if lo[i] < nxt:
                long, nxt, extreme, accel = False, max(extreme, h[i]), lo[i], step
            elif h[i] > extreme:
                extreme, accel = h[i], min(accel + step, max_step)
        else:
            nxt = max(nxt, h[i - 1], h[i - 2])
            if h[i] > nxt:
                long, nxt, extreme, accel = True, min(extreme, lo[i]), h[i], step
            elif lo[i] < extreme:
                extreme, accel = lo[i], min(accel + step, max_step)
        sar[i] = nxt
        direction[i] = 1 if long else -1
    return pd.DataFrame({"sar": sar, "direction": direction}, index=high.index)


def ichimoku(high: pd.Series, low: pd.Series, close: pd.Series, conversion: int = 9, base: int = 26, span_b: int = 52, displacement: int = 26, include_lagging: bool = False) -> pd.DataFrame:
    """Ichimoku cloud.

    ``senkou_a`` and ``senkou_b`` are returned *already shifted forward* by
    ``displacement`` bars, so the value on a row is the cloud that was known for
    that bar. The lagging span is the close shifted backwards, which places
    future prices on past rows: it is only added when ``include_lagging`` is true
    and must never be used as a signal input.
    """
    conversion, base, span_b = check_period(conversion, "conversion"), check_period(base, "base"), check_period(span_b, "span_b")
    displacement = check_period(displacement, "displacement")
    high, low, close = as_series(high, "high"), as_series(low, "low"), as_series(close, "close")

    def mid(n: int) -> pd.Series:
        return (high.rolling(n, min_periods=n).max() + low.rolling(n, min_periods=n).min()) / 2.0

    tenkan, kijun = mid(conversion), mid(base)
    out = pd.DataFrame({"tenkan": tenkan, "kijun": kijun, "senkou_a": ((tenkan + kijun) / 2.0).shift(displacement), "senkou_b": mid(span_b).shift(displacement)})
    if include_lagging:
        out["chikou"] = close.shift(-displacement)
    return out
