"""Each indicator against a slow, obviously correct reference written out by hand."""
import numpy as np
import pandas as pd
import pytest

import crypto_indicators as ci

CLOSE = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64, 46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57, 43.42, 42.66, 43.13]


def test_sma_by_hand():
    out = ci.sma(pd.Series([1.0, 2, 3, 4, 5]), 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2:].tolist() == [2.0, 3.0, 4.0]


def test_wma_by_hand():
    out = ci.wma(pd.Series([1.0, 2, 3, 4]), 3)
    assert out.iloc[2] == pytest.approx((1 * 1 + 2 * 2 + 3 * 3) / 6)
    assert out.iloc[3] == pytest.approx((2 * 1 + 3 * 2 + 4 * 3) / 6)


def test_ema_recursion():
    s = pd.Series(CLOSE)
    out = ci.ema(s, 10)
    k = 2 / 11
    prev = np.mean(CLOSE[:10])
    assert out.iloc[9] == pytest.approx(prev)
    for i in range(10, len(CLOSE)):
        prev = CLOSE[i] * k + prev * (1 - k)
        assert out.iloc[i] == pytest.approx(prev)
    assert out.iloc[:9].isna().all()


def test_rsi_matches_wilder_worked_example():
    # 14-period RSI of the widely published worked example for this price series
    out = ci.rsi(pd.Series(CLOSE), 14)
    gains = [max(CLOSE[i] - CLOSE[i - 1], 0) for i in range(1, len(CLOSE))]
    losses = [max(CLOSE[i - 1] - CLOSE[i], 0) for i in range(1, len(CLOSE))]
    ag, al = np.mean(gains[:14]), np.mean(losses[:14])
    expected = [100 - 100 / (1 + ag / al)]
    for g, lo in zip(gains[14:], losses[14:]):
        ag, al = (ag * 13 + g) / 14, (al * 13 + lo) / 14
        expected.append(100 - 100 / (1 + ag / al))
    assert out.iloc[:14].isna().all()
    np.testing.assert_allclose(out.iloc[14:].to_numpy(), expected, rtol=1e-10)
    assert out.iloc[14] == pytest.approx(70.46, abs=0.01)
    assert out.iloc[15] == pytest.approx(66.25, abs=0.01)


def test_rsi_edges():
    assert ci.rsi(pd.Series(np.arange(1.0, 40)), 14).iloc[-1] == 100.0
    assert ci.rsi(pd.Series(np.arange(40.0, 1, -1)), 14).iloc[-1] == 0.0
    assert ci.rsi(pd.Series([5.0] * 40), 14).iloc[-1] == 50.0


def test_macd_is_difference_of_emas(ohlcv):
    out = ci.macd(ohlcv.close)
    np.testing.assert_allclose(out.macd.dropna(), (ci.ema(ohlcv.close, 12) - ci.ema(ohlcv.close, 26)).dropna())
    np.testing.assert_allclose(out.histogram.dropna(), (out.macd - out.signal).dropna())


def test_true_range_and_atr(ohlcv):
    h, lo, c = ohlcv.high.to_numpy(), ohlcv.low.to_numpy(), ohlcv.close.to_numpy()
    tr = [h[0] - lo[0]] + [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, len(c))]
    np.testing.assert_allclose(ci.true_range(ohlcv.high, ohlcv.low, ohlcv.close), tr)
    prev = np.mean(tr[:14])
    out = ci.atr(ohlcv.high, ohlcv.low, ohlcv.close, 14)
    assert out.iloc[13] == pytest.approx(prev)
    for i in range(14, 60):
        prev = (prev * 13 + tr[i]) / 14
        assert out.iloc[i] == pytest.approx(prev)


def test_bollinger(ohlcv):
    out = ci.bollinger_bands(ohlcv.close, 20, 2.0)
    window = ohlcv.close.iloc[30:50].to_numpy()
    assert out.middle.iloc[49] == pytest.approx(window.mean())
    assert out.upper.iloc[49] == pytest.approx(window.mean() + 2 * window.std())
    assert out.lower.iloc[49] == pytest.approx(window.mean() - 2 * window.std())
    assert out.percent_b.iloc[49] == pytest.approx((window[-1] - out.lower.iloc[49]) / (out.upper.iloc[49] - out.lower.iloc[49]))


def test_stochastic_and_williams(ohlcv):
    i = 120
    hh, ll, c = ohlcv.high.iloc[i - 13:i + 1].max(), ohlcv.low.iloc[i - 13:i + 1].min(), ohlcv.close.iloc[i]
    raw = ci.stochastic(ohlcv.high, ohlcv.low, ohlcv.close, 14, smooth_k=1)
    assert raw.k.iloc[i] == pytest.approx(100 * (c - ll) / (hh - ll))
    assert ci.williams_r(ohlcv.high, ohlcv.low, ohlcv.close, 14).iloc[i] == pytest.approx(-100 * (hh - c) / (hh - ll))
    assert raw.k.iloc[i] - ci.williams_r(ohlcv.high, ohlcv.low, ohlcv.close, 14).iloc[i] == pytest.approx(100)


def test_cci(ohlcv):
    i = 90
    tp = ((ohlcv.high + ohlcv.low + ohlcv.close) / 3).iloc[i - 19:i + 1].to_numpy()
    expected = (tp[-1] - tp.mean()) / (0.015 * np.abs(tp - tp.mean()).mean())
    assert ci.cci(ohlcv.high, ohlcv.low, ohlcv.close, 20).iloc[i] == pytest.approx(expected)


def test_mfi(ohlcv):
    i = 80
    tp = ((ohlcv.high + ohlcv.low + ohlcv.close) / 3).to_numpy()
    v = ohlcv.volume.to_numpy()
    pos = sum(tp[j] * v[j] for j in range(i - 13, i + 1) if tp[j] > tp[j - 1])
    neg = sum(tp[j] * v[j] for j in range(i - 13, i + 1) if tp[j] < tp[j - 1])
    assert ci.mfi(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, 14).iloc[i] == pytest.approx(100 - 100 / (1 + pos / neg))


def test_obv_by_hand():
    out = ci.obv(pd.Series([10.0, 11, 11, 10, 12]), pd.Series([5.0, 7, 9, 4, 6]))
    assert out.tolist() == [0.0, 7.0, 7.0, 3.0, 9.0]


def test_vwap_resets_each_day(ohlcv):
    out = ci.vwap(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, anchor="D")
    day = ohlcv.iloc[24:48]
    tp = (day.high + day.low + day.close) / 3
    assert out.iloc[24] == pytest.approx(tp.iloc[0])
    assert out.iloc[47] == pytest.approx((tp * day.volume).sum() / day.volume.sum())
    whole = ci.vwap(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, anchor=None)
    all_tp = (ohlcv.high + ohlcv.low + ohlcv.close) / 3
    assert whole.iloc[-1] == pytest.approx((all_tp * ohlcv.volume).sum() / ohlcv.volume.sum())


def test_donchian_keltner(ohlcv):
    d = ci.donchian_channels(ohlcv.high, ohlcv.low, 20)
    assert d.upper.iloc[60] == ohlcv.high.iloc[41:61].max()
    assert d.lower.iloc[60] == ohlcv.low.iloc[41:61].min()
    k = ci.keltner_channels(ohlcv.high, ohlcv.low, ohlcv.close, 20, 10, 2.0)
    np.testing.assert_allclose((k.upper - k.middle).dropna(), (2 * ci.atr(ohlcv.high, ohlcv.low, ohlcv.close, 10)).loc[k.upper.dropna().index])


def test_roc_momentum_zscore(ohlcv):
    c = ohlcv.close
    assert ci.roc(c, 12).iloc[50] == pytest.approx(100 * (c.iloc[50] / c.iloc[38] - 1))
    assert ci.momentum(c, 10).iloc[50] == pytest.approx(c.iloc[50] - c.iloc[40])
    w = c.iloc[31:51].to_numpy()
    assert ci.zscore(c, 20).iloc[50] == pytest.approx((w[-1] - w.mean()) / w.std())


def test_adx_reference(ohlcv):
    h, lo, c = ohlcv.high.to_numpy(), ohlcv.low.to_numpy(), ohlcv.close.to_numpy()
    n = 14
    tr, pdm, mdm = [], [], []
    for i in range(1, len(c)):
        up, dn = h[i] - h[i - 1], lo[i - 1] - lo[i]
        pdm.append(up if up > dn and up > 0 else 0.0)
        mdm.append(dn if dn > up and dn > 0 else 0.0)
        tr.append(max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])))
    s_tr, s_p, s_m = np.mean(tr[:n]), np.mean(pdm[:n]), np.mean(mdm[:n])
    dx = []
    for i in range(n - 1, len(tr)):
        if i >= n:
            s_tr, s_p, s_m = (s_tr * (n - 1) + tr[i]) / n, (s_p * (n - 1) + pdm[i]) / n, (s_m * (n - 1) + mdm[i]) / n
        pdi, mdi = 100 * s_p / s_tr, 100 * s_m / s_tr
        dx.append(100 * abs(pdi - mdi) / (pdi + mdi))
    value = np.mean(dx[:n])
    for x in dx[n:]:
        value = (value * (n - 1) + x) / n
    out = ci.adx(ohlcv.high, ohlcv.low, ohlcv.close, n)
    assert out.adx.iloc[-1] == pytest.approx(value)
    assert out.adx.iloc[: 2 * n - 1].isna().all() and not np.isnan(out.adx.iloc[2 * n - 1])


def test_aroon(ohlcv):
    i, n = 100, 25
    window = ohlcv.high.iloc[i - n:i + 1].to_numpy()
    bars_since = n - (len(window) - 1 - int(np.argmax(window[::-1])))
    out = ci.aroon(ohlcv.high, ohlcv.low, n)
    assert out.aroon_up.iloc[i] == pytest.approx(100 * (n - bars_since) / n)
    assert out.aroon_up.dropna().between(0, 100).all() and out.aroon_down.dropna().between(0, 100).all()


def test_ichimoku_alignment(ohlcv):
    out = ci.ichimoku(ohlcv.high, ohlcv.low, ohlcv.close)
    i = 200
    assert out.tenkan.iloc[i] == pytest.approx((ohlcv.high.iloc[i - 8:i + 1].max() + ohlcv.low.iloc[i - 8:i + 1].min()) / 2)
    assert out.senkou_a.iloc[i] == pytest.approx((out.tenkan.iloc[i - 26] + out.kijun.iloc[i - 26]) / 2)
    assert "chikou" not in out
    lag = ci.ichimoku(ohlcv.high, ohlcv.low, ohlcv.close, include_lagging=True)
    assert lag.chikou.iloc[i] == ohlcv.close.iloc[i + 26]


def test_volume_flow(ohlcv):
    mult = ((ohlcv.close - ohlcv.low) - (ohlcv.high - ohlcv.close)) / (ohlcv.high - ohlcv.low)
    mfv = mult * ohlcv.volume
    assert ci.ad_line(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume).iloc[-1] == pytest.approx(mfv.sum())
    assert ci.cmf(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, 20).iloc[70] == pytest.approx(mfv.iloc[51:71].sum() / ohlcv.volume.iloc[51:71].sum())
    assert ci.vwma(ohlcv.close, ohlcv.volume, 20).iloc[70] == pytest.approx((ohlcv.close * ohlcv.volume).iloc[51:71].sum() / ohlcv.volume.iloc[51:71].sum())


def test_double_and_triple_ema(ohlcv):
    e1 = ci.ema(ohlcv.close, 10)
    e2 = ci.ema(e1, 10)
    np.testing.assert_allclose(ci.dema(ohlcv.close, 10).dropna(), (2 * e1 - e2).dropna())
    np.testing.assert_allclose(ci.tema(ohlcv.close, 10).dropna(), (3 * e1 - 3 * e2 + ci.ema(e2, 10)).dropna())
