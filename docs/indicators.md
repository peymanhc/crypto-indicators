# Indicator reference

Notation: $C_t$, $H_t$, $L_t$, $V_t$ are the close, high, low and volume of bar $t$; $n$ is the period. Every output is NaN until enough bars exist.

## Shared building blocks

**Recursive average.** `ema` and `rma` use $y_t = \alpha x_t + (1-\alpha) y_{t-1}$, seeded with the simple mean of the first $n$ valid values. `ema` uses $\alpha = \frac{2}{n+1}$; `rma` (Wilder) uses $\alpha = \frac{1}{n}$.

**True range.** $TR_t = \max(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|)$; the first bar uses $H_t - L_t$.

**Typical price.** $TP_t = \frac{H_t + L_t + C_t}{3}$.

## Moving averages

| Function | Definition |
|---|---|
| `sma(x, n)` | $\frac{1}{n}\sum_{i=0}^{n-1} x_{t-i}$ |
| `ema(x, n)` | recursive average, $\alpha = \frac{2}{n+1}$ |
| `rma(x, n)` | recursive average, $\alpha = \frac{1}{n}$ (Wilder, 1978) |
| `wma(x, n)` | $\frac{\sum_{i=1}^{n} i\, x_{t-n+i}}{n(n+1)/2}$ |
| `hma(x, n)` | $WMA\big(2\,WMA(x, n/2) - WMA(x, n),\ \sqrt{n}\big)$ (Hull, 2005) |
| `dema(x, n)` | $2E_1 - E_2$ where $E_1 = EMA(x)$, $E_2 = EMA(E_1)$ (Mulloy, 1994) |
| `tema(x, n)` | $3E_1 - 3E_2 + E_3$ |
| `vwma(c, v, n)` | $\frac{\sum C V}{\sum V}$ over the window |

## Trend

| Function | Definition |
|---|---|
| `macd(c, 12, 26, 9)` | line $= EMA_{12}(C) - EMA_{26}(C)$; signal $= EMA_9(\text{line})$; histogram $=$ line $-$ signal (Appel) |
| `adx(h, l, c, n)` | $+DM = H_t - H_{t-1}$ if it exceeds $L_{t-1} - L_t$ and is positive, else 0 (and the mirror for $-DM$). $\pm DI = 100\,\frac{RMA(\pm DM)}{RMA(TR)}$, $DX = 100\,\frac{|{+DI} - {-DI}|}{{+DI} + {-DI}}$, $ADX = RMA(DX)$ (Wilder). First value at bar $2n$. |
| `aroon(h, l, n)` | up $= 100\,\frac{n - \text{bars since the highest high of the last } n+1 \text{ bars}}{n}$; down likewise for the low; oscillator $=$ up $-$ down (Chande) |
| `supertrend(h, l, c, n, m)` | basic bands $\frac{H+L}{2} \pm m\,ATR_n$. The upper band can only fall and the lower band can only rise while price stays inside. Direction flips to down when the close falls below the lower band and to up when it rises above the upper band. |
| `parabolic_sar(h, l, step, max_step)` | $SAR_{t+1} = SAR_t + AF\,(EP - SAR_t)$, with $AF$ rising by `step` at each new extreme up to `max_step`; the stop never enters the range of the two previous bars and the position reverses when price crosses it (Wilder) |
| `ichimoku(h, l, c, 9, 26, 52, 26)` | tenkan and kijun are the midpoints of the highest high and lowest low over 9 and 26 bars; senkou A $= \frac{\text{tenkan}+\text{kijun}}{2}$ and senkou B (52-bar midpoint) are shifted forward 26 bars. The lagging span is the close shifted back 26 bars and is returned only on request. |

## Momentum

| Function | Definition |
|---|---|
| `rsi(c, n)` | $100 - \frac{100}{1 + RS}$, $RS = \frac{RMA(\text{gains})}{RMA(\text{losses})}$ (Wilder). 100 when there are no losses, 50 when price is flat. |
| `stochastic(h, l, c, n, k, d)` | raw $\%K = 100\,\frac{C - LL_n}{HH_n - LL_n}$, smoothed by an SMA of `k` bars; $\%D = SMA_d(\%K)$ (Lane) |
| `stoch_rsi(c, ...)` | the stochastic formula applied to the RSI, scaled 0 to 100 (Chande and Kroll) |
| `cci(h, l, c, n)` | $\frac{TP - SMA_n(TP)}{0.015 \cdot MD}$, $MD$ the mean absolute deviation of $TP$ in the window (Lambert) |
| `williams_r(h, l, c, n)` | $-100\,\frac{HH_n - C}{HH_n - LL_n}$ |
| `roc(x, n)` | $100\,\frac{x_t - x_{t-n}}{x_{t-n}}$ |
| `momentum(x, n)` | $x_t - x_{t-n}$ |
| `tsi(c, 25, 13)` | $100\,\frac{EMA_{13}(EMA_{25}(\Delta C))}{EMA_{13}(EMA_{25}(|\Delta C|))}$ (Blau) |
| `awesome_oscillator(h, l)` | $SMA_5(\frac{H+L}{2}) - SMA_{34}(\frac{H+L}{2})$ (Williams) |

## Volatility

| Function | Definition |
|---|---|
| `true_range`, `atr(h, l, c, n)` | $ATR = RMA_n(TR)$ |
| `natr` | $100\,\frac{ATR}{C}$ |
| `bollinger_bands(c, n, k)` | middle $= SMA_n$; bands $= $ middle $\pm k\sigma$ with the population standard deviation; $\%B = \frac{C - \text{lower}}{\text{upper} - \text{lower}}$; bandwidth $= \frac{\text{upper} - \text{lower}}{\text{middle}}$ |
| `keltner_channels(h, l, c, n, a, m)` | $EMA_n(C) \pm m\,ATR_a$ |
| `donchian_channels(h, l, n)` | highest high and lowest low of the last $n$ bars, **including the current bar**. Shift by one bar before testing for a breakout of the same bar. |
| `historical_volatility(c, n, N)` | sample standard deviation of $\ln\frac{C_t}{C_{t-1}}$ over $n$ bars times $\sqrt{N}$ ($N = 365$ by default) |
| `zscore(x, n)` | $\frac{x - SMA_n(x)}{\sigma_n(x)}$ |

## Volume

| Function | Definition |
|---|---|
| `obv(c, v)` | running sum of $V$ signed by the direction of the close (Granville) |
| `vwap(h, l, c, v, anchor)` | $\frac{\sum TP \cdot V}{\sum V}$ since the anchor (each UTC day by default) |
| `mfi(h, l, c, v, n)` | $100 - \frac{100}{1 + \frac{\sum \text{positive flow}}{\sum \text{negative flow}}}$ with flow $= TP \cdot V$, positive when $TP$ rose |
| `ad_line(h, l, c, v)` | running sum of $\frac{(C-L)-(H-C)}{H-L}\,V$ (Chaikin) |
| `cmf(h, l, c, v, n)` | the same money flow volume summed over $n$ bars, divided by the volume of those bars |
| `force_index(c, v, n)` | $EMA_n(\Delta C \cdot V)$ (Elder) |

## Differences you may see against other platforms

- Some libraries start an EMA at the first value instead of an SMA seed. Results converge after roughly $3n$ bars.
- Some charting platforms compute Bollinger Bands with the sample deviation ($n-1$).
- Session VWAP on a stock exchange resets at the market open; here it resets at 00:00 UTC.
