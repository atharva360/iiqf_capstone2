"""Phase B: technical indicators, pure pandas (no TA-Lib needed).

Every function is CAUSAL: value at row t uses rows <= t only. tests/test_causality.py
proves this by recomputing on truncated data.

Price-level indicators (SMA, EMA, Bollinger, ...) are converted to scale-free ratios
(e.g. Close/SMA-1) so a pooled model across stocks is meaningful.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_INFO = {
    # name prefix -> (family, financial intuition)
    "sma": ("Trend", "Price vs its n-day average: above = uptrend, below = downtrend."),
    "ema": ("Trend", "Like SMA but reacts faster to recent prices."),
    "macd": ("Trend", "Gap between fast and slow EMA: trend direction and strength."),
    "adx": ("Trend", "Trend strength (not direction). High = strong trend."),
    "rsi": ("Momentum", "Share of recent gains vs losses. High = overbought, low = oversold."),
    "roc": ("Momentum", "Percent price change over n days."),
    "stoch": ("Momentum", "Where close sits inside recent high-low range."),
    "willr": ("Momentum", "Same idea as stochastic, inverted scale."),
    "bb": ("Volatility", "Position / width of price vs Bollinger bands."),
    "atr": ("Volatility", "Average daily range as % of price: typical movement size."),
    "vol": ("Volatility", "Rolling std of returns: recent risk."),
    "obv": ("Volume", "Cumulative volume signed by price direction: buying/selling pressure."),
    "volma": ("Volume", "Today's volume vs its average: unusual activity."),
    "volchg": ("Volume", "Day-over-day volume change."),
    "mfi": ("Volume", "Money-flow RSI: price momentum weighted by volume."),
    "lag": ("Return/risk", "Past returns: short-term continuation or reversal."),
    "mdd": ("Return/risk", "Worst peak-to-trough fall in recent window."),
    "gap": ("Return/risk", "Overnight gap: news arriving while market closed."),
    "intraday": ("Return/risk", "Open-to-close return of the day."),
}


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = _wilder(d.clip(lower=0), n)
    dn = _wilder((-d).clip(lower=0), n)
    rs = up / dn
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0).where(up.notna())


def true_range(h, l, c):
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h, l, c, n=14):
    return _wilder(true_range(h, l, c), n)


def adx(h, l, c, n=14):
    up, down = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=h.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=h.index)
    a = atr(h, l, c, n)
    pdi = 100 * _wilder(plus_dm, n) / a
    mdi = 100 * _wilder(minus_dm, n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return _wilder(dx.fillna(0).where(a.notna()), n)


def stochastic(h, l, c, n=14, d=3):
    ll, hh = l.rolling(n, min_periods=n).min(), h.rolling(n, min_periods=n).max()
    k = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d, min_periods=d).mean()


def williams_r(h, l, c, n=14):
    ll, hh = l.rolling(n, min_periods=n).min(), h.rolling(n, min_periods=n).max()
    return -100 * (hh - c) / (hh - ll).replace(0, np.nan)


def obv(c, v):
    return (np.sign(c.diff()).fillna(0) * v).cumsum()


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    mf = tp * v
    d = tp.diff()
    pos = mf.where(d > 0, 0.0).rolling(n, min_periods=n).sum()
    neg = mf.where(d < 0, 0.0).rolling(n, min_periods=n).sum()
    out = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    return out.where(neg != 0, 100.0).where(pos.notna())


def rolling_max_drawdown(c, n=60):
    dd = c / c.rolling(n, min_periods=n).max() - 1
    return dd.rolling(n, min_periods=n).min()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """df has Open, High, Low, Close, Volume (already adjusted) for ONE ticker.
    Returns a frame of features only (same index). No future data used."""
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"].astype(float)
    r = c.pct_change()
    f = pd.DataFrame(index=df.index)

    # Trend
    for n in (10, 20, 50, 100, 200):
        f[f"sma_{n}_ratio"] = c / sma(c, n) - 1
    for n in (12, 26):
        f[f"ema_{n}_ratio"] = c / ema(c, n) - 1
    macd_line = ema(c, 12) - ema(c, 26)
    macd_sig = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd_pct"] = macd_line / c
    f["macd_signal_pct"] = macd_sig / c
    f["macd_hist_pct"] = (macd_line - macd_sig) / c
    f["adx_14"] = adx(h, l, c, 14)

    # Momentum
    f["rsi_14"] = rsi(c, 14)
    f["roc_10"] = c.pct_change(10)
    k, d = stochastic(h, l, c, 14, 3)
    f["stoch_k"], f["stoch_d"] = k, d
    f["willr_14"] = williams_r(h, l, c, 14)

    # Volatility
    mid, sd = sma(c, 20), c.rolling(20, min_periods=20).std()
    upper, lower = mid + 2 * sd, mid - 2 * sd
    f["bb_pctb"] = (c - lower) / (upper - lower).replace(0, np.nan)
    f["bb_width"] = (upper - lower) / mid
    f["atr_14_pct"] = atr(h, l, c, 14) / c
    f["vol_20"] = r.rolling(20, min_periods=20).std()

    # Volume / price-volume
    f["obv_chg_20"] = obv(c, v).diff(20) / v.rolling(20, min_periods=20).sum().replace(0, np.nan)
    f["volma_ratio_20"] = v / v.rolling(20, min_periods=20).mean().replace(0, np.nan) - 1
    f["volchg_1"] = v.pct_change().replace([np.inf, -np.inf], np.nan)
    f["mfi_14"] = mfi(h, l, c, v, 14)

    # Return and risk
    for n in (1, 5, 20):
        f[f"lag_ret_{n}"] = c.pct_change(n)
    f["mdd_60"] = rolling_max_drawdown(c, 60)
    f["gap_ret"] = o / c.shift(1) - 1
    f["intraday_ret"] = c / o - 1
    return f.replace([np.inf, -np.inf], np.nan)


def describe_feature(name: str) -> tuple[str, str]:
    for prefix in sorted(FEATURE_INFO, key=len, reverse=True):
        if name.startswith(prefix):
            return FEATURE_INFO[prefix]
    return ("Other", "")
