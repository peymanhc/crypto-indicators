"""Draws the charts in assets/ from the bundled BTC/USDT daily candles.

    pip install -e ".[charts]"
    python examples/make_charts.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import crypto_indicators as ci

ROOT = Path(__file__).resolve().parents[1]
NAVY, PANEL, GRID, TEXT, BLUE, CYAN, AMBER, RED, GREEN = "#07111f", "#0b1a30", "#16294a", "#c9d6ee", "#2f81ff", "#7cc4ff", "#ffb547", "#ff5d73", "#2fd38a"
plt.rcParams.update({"figure.facecolor": NAVY, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
                     "grid.color": GRID, "axes.grid": True, "font.size": 10, "legend.frameon": False, "savefig.facecolor": NAVY})


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "examples" / "data" / "btcusdt_1d.csv")
    df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)
    return df.iloc[-260:]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(ROOT / "assets" / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote assets/" + name)


def main() -> None:
    df = load()
    h, lo, c, v = df.high, df.low, df.close, df.volume

    fig, (a, b, d) = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 1.2]})
    bands = ci.bollinger_bands(c)
    a.plot(c, color=TEXT, lw=1.2, label="BTC/USDT close")
    a.plot(ci.ema(c, 50), color=AMBER, lw=1.2, label="EMA 50")
    a.fill_between(c.index, bands.lower, bands.upper, color=BLUE, alpha=.15, label="Bollinger Bands (20, 2)")
    a.legend(loc="upper left", ncols=3)
    a.set_title("Trend and volatility overlays", loc="left", fontweight="bold")
    b.plot(ci.rsi(c), color=CYAN, lw=1.2)
    b.axhline(70, color=RED, lw=.8, ls="--")
    b.axhline(30, color=GREEN, lw=.8, ls="--")
    b.set_ylabel("RSI 14")
    m = ci.macd(c)
    d.bar(m.index, m.histogram, color=[GREEN if x >= 0 else RED for x in m.histogram.fillna(0)], width=.8)
    d.plot(m.macd, color=BLUE, lw=1.1)
    d.plot(m.signal, color=AMBER, lw=1.1)
    d.set_ylabel("MACD")
    save(fig, "chart-overview.png")

    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    st = ci.supertrend(h, lo, c)
    a.plot(c, color=TEXT, lw=1.1, label="close")
    a.plot(st.supertrend.where(st.direction == 1), color=GREEN, lw=1.6, label="Supertrend, uptrend")
    a.plot(st.supertrend.where(st.direction == -1), color=RED, lw=1.6, label="Supertrend, downtrend")
    ps = ci.parabolic_sar(h, lo)
    a.scatter(ps.index, ps.sar, s=5, color=CYAN, label="Parabolic SAR")
    a.legend(loc="upper left", ncols=4)
    a.set_title("Trailing-stop indicators", loc="left", fontweight="bold")
    x = ci.adx(h, lo, c)
    b.plot(x.adx, color=AMBER, lw=1.3, label="ADX")
    b.plot(x.plus_di, color=GREEN, lw=.9, label="+DI")
    b.plot(x.minus_di, color=RED, lw=.9, label="-DI")
    b.legend(loc="upper left", ncols=3)
    save(fig, "chart-trend.png")

    fig, (a, b, d) = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 1.2]})
    cloud = ci.ichimoku(h, lo, c)
    a.plot(c, color=TEXT, lw=1.1, label="close")
    a.plot(cloud.tenkan, color=CYAN, lw=.9, label="Tenkan")
    a.plot(cloud.kijun, color=AMBER, lw=.9, label="Kijun")
    a.fill_between(c.index, cloud.senkou_a, cloud.senkou_b, where=cloud.senkou_a >= cloud.senkou_b, color=GREEN, alpha=.18)
    a.fill_between(c.index, cloud.senkou_a, cloud.senkou_b, where=cloud.senkou_a < cloud.senkou_b, color=RED, alpha=.18)
    a.legend(loc="upper left", ncols=3)
    a.set_title("Ichimoku cloud with volume flow", loc="left", fontweight="bold")
    b.plot(ci.obv(c, v), color=BLUE, lw=1.1)
    b.set_ylabel("OBV")
    d.plot(ci.mfi(h, lo, c, v), color=CYAN, lw=1.1)
    d.axhline(80, color=RED, lw=.8, ls="--")
    d.axhline(20, color=GREEN, lw=.8, ls="--")
    d.set_ylabel("MFI 14")
    save(fig, "chart-ichimoku-volume.png")


if __name__ == "__main__":
    main()
