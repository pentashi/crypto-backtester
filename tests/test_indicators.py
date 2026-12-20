"""Tests for bt.indicators.

ATR/ADX are cross-checked against an independent textbook (Wilder) reference
implemented here with plain Python lists -- a second code path, not a copy
of the implementation under test.
"""

import numpy as np
import pandas as pd
import pytest

from bt import indicators as ind


def candles(highs, lows, closes):
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": closes, "high": highs, "low": lows, "close": closes, "volume": 1.0},
        index=idx,
    )


# ---- SMA / EMA / Bollinger -------------------------------------------------


def test_sma_values():
    s = pd.Series(range(1, 31), dtype=float)
    out = ind.sma(s, 20)
    assert out.iloc[:19].isna().all()
    assert out.iloc[19] == pytest.approx(10.5)          # mean(1..20)
    assert out.iloc[29] == pytest.approx(20.5)          # mean(11..30)


def test_ema_recursive_and_min_periods():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ind.ema(s, 3)  # alpha = 0.5
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(2.25)           # .5*3 + .5*1.5
    assert out.iloc[4] == pytest.approx(4.0625)
    # constant input -> constant output once defined
    c = ind.ema(pd.Series([7.0] * 250), 200)
    assert c.iloc[199] == pytest.approx(7.0)


def test_bollinger_bands():
    rng = np.random.default_rng(1)
    s = pd.Series(100 + rng.normal(0, 2, 50).cumsum())
    bb = ind.bollinger(s, 20, 2.0)
    win = s.iloc[:20]
    expected_mid = win.mean()
    expected_sd = win.std(ddof=0)  # population stdev
    assert bb["bb_mid"].iloc[19] == pytest.approx(expected_mid)
    assert bb["bb_up"].iloc[19] == pytest.approx(expected_mid + 2 * expected_sd)
    assert bb["bb_lo"].iloc[19] == pytest.approx(expected_mid - 2 * expected_sd)


# ---- true range ------------------------------------------------------------


def test_true_range_cases():
    # bar0: no prev close -> h-l = 2
    # bar1: pc=11; h-l=3 dominates |h-pc|=1, |l-pc|=2 -> 3
    # bar2: pc=14 > h=13 (gap up); |l-pc|=2 dominates -> 2
    df = candles(highs=[12.0, 12.0, 13.0], lows=[10.0, 9.0, 12.0],
                 closes=[11.0, 14.0, 13.0])
    tr = ind.true_range(df)
    assert list(tr) == [2.0, 3.0, 2.0]


# ---- wilder smoothing ------------------------------------------------------


def test_wilder_smooth_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    out = ind.wilder_smooth(s, 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(2.0)            # mean(1,2,3)
    assert out.iloc[3] == pytest.approx(8 / 3)          # (2*2+4)/3
    assert out.iloc[4] == pytest.approx(31 / 9)         # (8/3*2+5)/3
    assert out.iloc[5] == pytest.approx(116 / 27)


def test_wilder_smooth_skips_leading_nans_and_short_input():
    s = pd.Series([np.nan, np.nan, 1.0, 2.0, 3.0, 4.0])
    out = ind.wilder_smooth(s, 3)
    assert out.iloc[:4].isna().all()
    assert out.iloc[4] == pytest.approx(2.0)            # mean(1,2,3)
    assert out.iloc[5] == pytest.approx(8 / 3)
    assert ind.wilder_smooth(pd.Series([1.0, 2.0]), 3).isna().all()


# ---- ATR -------------------------------------------------------------------


def test_atr_flat_market():
    df = candles([11.0] * 30, [9.0] * 30, [10.0] * 30)  # TR = 2 every bar
    out = ind.atr(df, 14)
    assert out.iloc[:13].isna().all()
    assert out.iloc[13] == pytest.approx(2.0)
    assert out.iloc[29] == pytest.approx(2.0)


def test_atr_hand_computed():
    # TRs: bar0 = 2 (h-l), bar1 = 3 (h-l), bar2 = 4 (h-l)
    df = candles(highs=[12.0, 13.0, 14.0], lows=[10.0, 10.0, 10.0],
                 closes=[11.0, 12.0, 11.0])
    out = ind.atr(df, 3)
    assert out.iloc[2] == pytest.approx(3.0)            # mean(2,3,4)


# ---- independent textbook references ---------------------------------------


def _ref_wilder(xs, n):
    out = [None] * len(xs)
    first = next((i for i, v in enumerate(xs) if v is not None), None)
    if first is None or len(xs) - first < n:
        return out
    out[first + n - 1] = sum(xs[first:first + n]) / n
    for i in range(first + n, len(xs)):
        out[i] = out[i - 1] if xs[i] is None else out[i - 1] * (n - 1) / n + xs[i] / n
    return out


def _ref_trs(high, low, close):
    trs = [high[0] - low[0]]
    for i in range(1, len(close)):
        trs.append(max(high[i] - low[i],
                       abs(high[i] - close[i - 1]),
                       abs(low[i] - close[i - 1])))
    return trs


def _ref_adx(high, low, close, n=14):
    trs = _ref_trs(high, low, close)
    pdm, mdm = [0.0], [0.0]
    for i in range(1, len(close)):
        u, dn = high[i] - high[i - 1], low[i - 1] - low[i]
        pdm.append(u if (u > dn and u > 0) else 0.0)
        mdm.append(dn if (dn > u and dn > 0) else 0.0)
    str_, sp, sm = (_ref_wilder(xs, n) for xs in (trs, pdm, mdm))
    pdi = [None if a is None else 100 * b / a for a, b in zip(str_, sp)]
    mdi = [None if a is None else 100 * b / a for a, b in zip(str_, sm)]
    dx = [None if p is None or (p + m) == 0 else 100 * abs(p - m) / (p + m)
          for p, m in zip(pdi, mdi)]
    return _ref_wilder(dx, n)


def test_atr_matches_independent_reference():
    rng = np.random.default_rng(7)
    n = 60
    close = 100 + rng.normal(0, 1, n).cumsum()
    high = close + rng.uniform(0.5, 1.5, n)
    low = close - rng.uniform(0.5, 1.5, n)
    df = candles(high, low, close)
    out = ind.atr(df, 14).to_numpy()
    ref = _ref_wilder(_ref_trs(list(high), list(low), list(close)), 14)
    for got, exp in zip(out, ref):
        if exp is None:
            assert np.isnan(got)
        else:
            assert got == pytest.approx(exp, rel=1e-10)


def test_adx_matches_independent_reference():
    rng = np.random.default_rng(11)
    n = 80
    close = 100 + rng.normal(0, 1.5, n).cumsum()
    high = close + rng.uniform(0.3, 1.2, n)
    low = close - rng.uniform(0.3, 1.2, n)
    df = candles(high, low, close)
    out = ind.adx(df, 14)["adx"].to_numpy()
    ref = _ref_adx(list(high), list(low), list(close), 14)
    for got, exp in zip(out, ref):
        if exp is None:
            assert np.isnan(got)
        else:
            assert got == pytest.approx(exp, rel=1e-10)


# ---- ADX behaviour ----------------------------------------------------------


def test_adx_first_valid_index():
    # TR smoothed needs 14 bars (idx 13); DX valid from idx 13;
    # ADX needs 14 DX values -> first valid at idx 26.
    rng = np.random.default_rng(3)
    n = 60
    close = 100 + rng.normal(0, 1, n).cumsum()
    df = candles(close + 1, close - 1, close)
    out = ind.adx(df, 14)["adx"]
    assert out.iloc[:26].isna().all()
    assert not np.isnan(out.iloc[26])


def test_adx_strong_trend_high_value():
    n = 80
    close = np.linspace(100, 200, n)          # monotonic uptrend
    df = candles(close + 1, close - 1, close)
    out = ind.adx(df, 14)["adx"]
    assert out.iloc[-1] > 90                  # +DI ~100, -DI ~0 -> DX ~100


def test_adx_flat_market_not_defined():
    df = candles([10.0] * 40, [10.0] * 40, [10.0] * 40)
    out = ind.adx(df, 14)["adx"]
    assert out.isna().all()                   # TR = 0 -> DI undefined


def test_adx_choppy_market_low_value():
    n = 80
    close = np.array([100 + (i % 4) for i in range(n)], dtype=float)  # sawtooth
    df = candles(close + 0.5, close - 0.5, close)
    out = ind.adx(df, 14)["adx"]
    assert out.iloc[-1] < 25


# ---- prepare() --------------------------------------------------------------


def test_prepare_adds_columns_without_mutation():
    rng = np.random.default_rng(5)
    n = 300
    close15 = 100 + rng.normal(0, 1, n).cumsum()
    df15 = candles(close15 + 1, close15 - 1, close15)
    close1h = 100 + rng.normal(0, 2, 250).cumsum()
    idx1h = pd.date_range("2025-01-01", periods=250, freq="1h", tz="UTC")
    df1h = pd.DataFrame({"open": close1h, "high": close1h + 1,
                         "low": close1h - 1, "close": close1h,
                         "volume": 1.0}, index=idx1h)
    cols15, cols1h = set(df15.columns), set(df1h.columns)

    d15, d1h = ind.prepare(df15, df1h)
    assert set(df15.columns) == cols15 and set(df1h.columns) == cols1h  # no mutation
    assert {"bb_mid", "atr14"} <= set(d15.columns)
    assert {"ema200", "adx14"} <= set(d1h.columns)
    assert not np.isnan(d1h["ema200"].iloc[199])
    assert not np.isnan(d15["bb_mid"].iloc[19])
