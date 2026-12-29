<p align="center"><img src="assets/banner.svg" alt="crypto-indicators: 37 technical indicators for crypto market data" width="100%"></p>

<p align="center">
<a href="https://github.com/peymanhc/crypto-indicators/actions/workflows/ci.yml"><img src="https://github.com/peymanhc/crypto-indicators/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
<a href="LICENSE"><img src="https://img.shields.io/github/license/peymanhc/crypto-indicators" alt="MIT license"></a>
<a href="https://github.com/peymanhc/crypto-indicators/releases"><img src="https://img.shields.io/github/v/release/peymanhc/crypto-indicators" alt="Latest release"></a>
<img src="https://img.shields.io/badge/python-3.10%2B-2f81ff" alt="Python 3.10 or newer">
</p>

# crypto-indicators

A small, typed Python library of **37 technical analysis indicators** for cryptocurrency market data. Every function takes plain `pandas` Series and returns a Series or DataFrame on the same index. There is no compiled extension, no hidden state and no dependency beyond `numpy` and `pandas`.

Three things set it apart from a quick copy of a formula:

- **No future data.** A test recomputes every indicator on a truncated history and requires the overlapping values to be identical. The one output that looks ahead by design (the Ichimoku lagging span) is off by default.
- **Checked numbers.** Each indicator is tested against a slow reference implementation written out by hand, plus range and edge-case checks (flat prices, short inputs, zero ranges).
- **Stated conventions.** RSI, ATR and ADX use Wilder's smoothing; EMAs are seeded with a simple average; Bollinger Bands use the population standard deviation. See [docs/indicators.md](docs/indicators.md) for every formula.

![RSI, MACD and Bollinger Bands on BTC/USDT daily candles](assets/chart-overview.png)

## Install

```bash
pip install git+https://github.com/peymanhc/crypto-indicators.git
```

Python 3.10 or newer. For the example charts add the `charts` extra after cloning: `pip install -e ".[charts]"`.

## Quick start

```python
import pandas as pd
import crypto_indicators as ci

df = pd.read_csv("examples/data/btcusdt_1d.csv")
df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)

df["rsi"] = ci.rsi(df.close, 14)
df["atr"] = ci.atr(df.high, df.low, df.close, 14)
macd = ci.macd(df.close)                      # columns: macd, signal, histogram
bands = ci.bollinger_bands(df.close, 20, 2)   # middle, upper, lower, percent_b, bandwidth
trend = ci.supertrend(df.high, df.low, df.close, 10, 3.0)   # supertrend, direction
```

Run `python examples/quickstart.py` for a working script and `python examples/make_charts.py` to redraw the charts on this page.

## Indicators

| Group | Functions |
|---|---|
| Moving averages | `sma`, `ema`, `wma`, `rma` (Wilder), `hma` (Hull), `dema`, `tema`, `vwma` |
| Trend | `macd`, `adx` (+DI, -DI), `aroon`, `supertrend`, `parabolic_sar`, `ichimoku` |
| Momentum | `rsi`, `stochastic`, `stoch_rsi`, `cci`, `williams_r`, `roc`, `momentum`, `tsi`, `awesome_oscillator` |
| Volatility | `true_range`, `atr`, `natr`, `bollinger_bands`, `keltner_channels`, `donchian_channels`, `historical_volatility`, `zscore` |
| Volume | `obv`, `vwap`, `mfi`, `ad_line`, `cmf`, `force_index` |

![Supertrend, Parabolic SAR and ADX](assets/chart-trend.png)

![Ichimoku cloud, OBV and MFI](assets/chart-ichimoku-volume.png)

The charts use the bundled sample of Binance BTC/USDT daily candles (`examples/data/btcusdt_1d.csv`). They illustrate the output; they are not trading advice.

## Design notes

- **Warm-up is NaN.** A value appears only once enough bars exist. Nothing is back-filled.
- **Inputs are not modified** and the output keeps the input index, so results join back with `df.join(...)`.
- **VWAP** restarts each UTC day by default (`anchor="D"`), which is the crypto convention for a 24/7 market. Pass `anchor=None` for a running VWAP.
- **Historical volatility** annualises with 365 periods by default because crypto trades every day.
- **Speed.** Recursive indicators (EMA, RSI, ATR, Supertrend, SAR) loop in Python. That is fine for hundreds of thousands of bars; it is not built for tick data.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The suite runs on Python 3.10 to 3.13 in CI.

## Related projects

- [crypto-backtesting](https://github.com/peymanhc/crypto-backtesting): a backtesting framework that turns signals into trades with fees, slippage and stops.
- [bitcoin-trading-strategies](https://github.com/peymanhc/bitcoin-trading-strategies): 20+ documented strategy examples built on these indicators.
- [awesome-crypto-trading-tools](https://github.com/peymanhc/awesome-crypto-trading-tools): a curated directory of trading tools and libraries.

## Using indicators without code

I maintain this library and also work on [LucyTrade](https://lucytrade.com), a no-code crypto strategy builder. If you want to combine indicators such as RSI, ADX or moving averages into rules and backtest them in a browser instead of a notebook, [try the strategy builder](https://lucytrade.com/?utm_source=github&utm_medium=referral&utm_campaign=crypto-indicators). This library is independent of it and shares no code with it.

## Contributing

New indicators and corrections are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first: every indicator needs a cited formula and a reference test.

## Disclaimer

This is software for research and education. Indicators describe past prices; they do not predict future ones. Nothing here is financial advice.

## License

[MIT](LICENSE)
