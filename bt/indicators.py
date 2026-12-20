"""Technical indicators used by the strategy.

Conventions (TradingView-compatible):
- EMA: standard recursive EMA, first defined value at index n-1.
- Bollinger: mid = SMA(n), bands = mid +/- mult * population stdev (ddof=0).
- ATR/ADX: Wilder smoothing -- seeded with the SMA of the first n values,
  then out_t = out_{t-1} * (n-1)/n + x_t/n.

Indicators are pure transforms: given a series of CLOSED candles they return
a value per index. No look-ahead inside these functions by construction --
each output at index i depends only on inputs at index <= i.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(close: pd.Series, n: int) -> pd.Series:
    return close.ewm(span=n, min_periods=n, adjust=False).mean()


def sma(close: pd.Series, n: int) -> pd.Series:
    return close.rolling(n).mean()


def bollinger(close: pd.Series, n: int = 20, mult: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n).std(ddof=0)
    return pd.DataFrame(
        {"bb_mid": mid, "bb_up": mid + mult * sd, "bb_lo": mid - mult * sd}
    )


def true_range(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    # max() skips NaN, so the first bar (no prev close) resolves to h - l.
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def wilder_smooth(s: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing with SMA seeding.

    Leading NaNs are skipped; the first output sits at the index where the
    first n consecutive valid inputs are complete. Interior NaNs carry the
    previous smoothed value forward.
    """
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    valid = ~np.isnan(vals)
    if valid.sum() < n:
        return pd.Series(out, index=s.index)
    first = int(np.argmax(valid))
    seed = vals[first:first + n]
    if np.isnan(seed).any():
        return pd.Series(out, index=s.index)
    prev = seed.mean()
    out[first + n - 1] = prev
    for i in range(first + n, len(vals)):
        v = vals[i]
        if not np.isnan(v):
            prev = prev * (n - 1) / n + v / n
        out[i] = prev
    return pd.Series(out, index=s.index)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder_smooth(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder ADX. Returns DataFrame with adx, plus_di, minus_di."""
    h, l = df["high"], df["low"]
    up = h.diff()
    down = -l.diff()
    # Bar 0 has NaN diffs -> both comparisons False -> DM = 0, the usual convention.
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)

    atr_s = atr(df, n).replace(0.0, np.nan)
    plus_di = 100 * wilder_smooth(plus_dm, n) / atr_s
    minus_di = 100 * wilder_smooth(minus_dm, n) / atr_s
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    return pd.DataFrame(
        {"adx": wilder_smooth(dx, n), "plus_di": plus_di, "minus_di": minus_di}
    )


def prepare(df15: pd.DataFrame, df1h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annotate candle frames with the indicators the strategy uses.

    15m: bb_mid (Bollinger 20,2 basis), atr14.
    1h:  ema200, adx14.
    Inputs are not mutated.
    """
    d15 = df15.copy()
    d15["bb_mid"] = bollinger(df15["close"])["bb_mid"]
    d15["atr14"] = atr(df15, 14)

    d1h = df1h.copy()
    d1h["ema200"] = ema(df1h["close"], 200)
    d1h["adx14"] = adx(df1h, 14)["adx"]
    return d15, d1h
