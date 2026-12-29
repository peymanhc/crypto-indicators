from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    """Seeded random walk with consistent highs and lows: 400 hourly bars."""
    rng = np.random.default_rng(7)
    close = 30000 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.006, 400))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.006, 400))
    volume = rng.uniform(50, 500, 400)
    index = pd.date_range("2024-01-01", periods=400, freq="h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)


@pytest.fixture(scope="session")
def btc() -> pd.DataFrame:
    path = Path(__file__).resolve().parents[1] / "examples" / "data" / "btcusdt_1d.csv"
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)
    return df
