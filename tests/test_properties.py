"""Properties every indicator must hold: bounds, shapes, validation and no use of future data."""
import numpy as np
import pandas as pd
import pytest

import crypto_indicators as ci


def all_outputs(df: pd.DataFrame) -> dict[str, pd.Series]:
    h, lo, c, v = df.high, df.low, df.close, df.volume
    frames = {
        "sma": ci.sma(c), "ema": ci.ema(c), "rma": ci.rma(c), "wma": ci.wma(c), "hma": ci.hma(c), "dema": ci.dema(c), "tema": ci.tema(c),
        "vwma": ci.vwma(c, v), "macd": ci.macd(c), "adx": ci.adx(h, lo, c), "aroon": ci.aroon(h, lo), "supertrend": ci.supertrend(h, lo, c),
        "parabolic_sar": ci.parabolic_sar(h, lo), "ichimoku": ci.ichimoku(h, lo, c), "true_range": ci.true_range(h, lo, c), "atr": ci.atr(h, lo, c),
        "natr": ci.natr(h, lo, c), "bollinger_bands": ci.bollinger_bands(c), "keltner_channels": ci.keltner_channels(h, lo, c),
        "donchian_channels": ci.donchian_channels(h, lo), "historical_volatility": ci.historical_volatility(c), "zscore": ci.zscore(c),
        "rsi": ci.rsi(c), "stochastic": ci.stochastic(h, lo, c), "stoch_rsi": ci.stoch_rsi(c), "cci": ci.cci(h, lo, c), "williams_r": ci.williams_r(h, lo, c),
        "roc": ci.roc(c), "momentum": ci.momentum(c), "tsi": ci.tsi(c), "awesome_oscillator": ci.awesome_oscillator(h, lo), "obv": ci.obv(c, v),
        "vwap": ci.vwap(h, lo, c, v), "mfi": ci.mfi(h, lo, c, v), "ad_line": ci.ad_line(h, lo, c, v), "cmf": ci.cmf(h, lo, c, v), "force_index": ci.force_index(c, v),
    }
    flat: dict[str, pd.Series] = {}
    for name, value in frames.items():
        if isinstance(value, pd.DataFrame):
            for col in value:
                flat[f"{name}.{col}"] = value[col]
        else:
            flat[name] = value
    return flat


def test_every_public_indicator_is_covered(ohlcv):
    names = {k.split(".")[0] for k in all_outputs(ohlcv)}
    assert names == set(ci.__all__)
    assert len(ci.__all__) >= 30


def test_outputs_keep_the_index_and_are_finite(ohlcv):
    for name, series in all_outputs(ohlcv).items():
        assert series.index.equals(ohlcv.index), name
        assert np.isfinite(series.dropna()).all(), name
        assert series.notna().sum() > 300, name


def test_no_future_data(ohlcv):
    """A value at bar t must not change when later bars are appended."""
    cut = 250
    full, part = all_outputs(ohlcv), all_outputs(ohlcv.iloc[:cut])
    for name in full:
        a, b = full[name].iloc[:cut], part[name]
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=name)


def test_bounds(ohlcv):
    out = all_outputs(ohlcv)
    for name in ("rsi", "mfi", "stochastic.k", "stochastic.d", "stoch_rsi.k", "stoch_rsi.d", "adx.adx", "adx.plus_di", "adx.minus_di"):
        assert out[name].dropna().between(-1e-9, 100 + 1e-9).all(), name
    assert out["williams_r"].dropna().between(-100 - 1e-9, 1e-9).all()
    assert out["tsi"].dropna().between(-100, 100).all()
    assert out["cmf"].dropna().between(-1, 1).all()
    assert (out["atr"].dropna() > 0).all() and (out["true_range"].dropna() >= 0).all()
    assert (out["bollinger_bands.upper"].dropna() >= out["bollinger_bands.lower"].dropna()).all()
    assert (out["donchian_channels.upper"].dropna() >= ohlcv.high.loc[out["donchian_channels.upper"].dropna().index]).all()
    assert set(out["supertrend.direction"].dropna().unique()) <= {1.0, -1.0}


def test_supertrend_side(ohlcv):
    st = ci.supertrend(ohlcv.high, ohlcv.low, ohlcv.close).dropna()
    close = ohlcv.close.loc[st.index]
    assert (st.supertrend[st.direction == 1] <= close[st.direction == 1]).all()
    assert (st.supertrend[st.direction == -1] >= close[st.direction == -1]).all()


def test_parabolic_sar_side(ohlcv):
    ps = ci.parabolic_sar(ohlcv.high, ohlcv.low).dropna()
    assert (ps.sar[ps.direction == 1] <= ohlcv.low.loc[ps.index][ps.direction == 1] + 1e-9).all()
    assert (ps.sar[ps.direction == -1] >= ohlcv.high.loc[ps.index][ps.direction == -1] - 1e-9).all()


def test_constant_series():
    flat = pd.Series([100.0] * 80)
    assert ci.sma(flat, 10).iloc[-1] == 100.0 and ci.ema(flat, 10).iloc[-1] == 100.0 and ci.hma(flat, 16).iloc[-1] == pytest.approx(100.0)
    assert ci.atr(flat, flat, flat).iloc[-1] == 0.0
    assert ci.macd(flat).macd.iloc[-1] == 0.0
    assert ci.bollinger_bands(flat).upper.iloc[-1] == 100.0


@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "14"])
def test_invalid_period(bad):
    with pytest.raises(ValueError):
        ci.sma(pd.Series([1.0, 2, 3]), bad)


def test_invalid_inputs(ohlcv):
    with pytest.raises(TypeError):
        ci.rsi([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        ci.macd(ohlcv.close, fast=26, slow=12)
    with pytest.raises(TypeError):
        ci.vwap(*(ohlcv.reset_index(drop=True)[c] for c in ("high", "low", "close", "volume")))


def test_short_input_returns_nan():
    short = pd.Series([1.0, 2.0, 3.0])
    assert ci.ema(short, 10).isna().all() and ci.rsi(short, 14).isna().all()


def test_real_btc_sample(btc):
    out = all_outputs(btc)
    assert len(btc) > 900
    for name, series in out.items():
        assert np.isfinite(series.dropna()).all(), name
