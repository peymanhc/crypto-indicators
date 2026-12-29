"""Loads the bundled candles and prints the latest value of a few indicators.

    python examples/quickstart.py
"""
from pathlib import Path

import pandas as pd

import crypto_indicators as ci

df = pd.read_csv(Path(__file__).resolve().parent / "data" / "btcusdt_1d.csv")
df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)

summary = pd.DataFrame({
    "close": df.close,
    "ema_50": ci.ema(df.close, 50),
    "rsi_14": ci.rsi(df.close, 14),
    "atr_14": ci.atr(df.high, df.low, df.close, 14),
    "adx_14": ci.adx(df.high, df.low, df.close, 14).adx,
    "supertrend_dir": ci.supertrend(df.high, df.low, df.close).direction,
})
print(summary.tail(5).round(2).to_string())
