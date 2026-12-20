"""Tests for bt.engine: fills, costs, sizing, halts, and look-ahead.

Indicator columns (bb_mid, atr14, ema200, adx14) are injected directly so
these tests exercise the engine in isolation.
"""

import numpy as np
import pandas as pd
import pytest

from bt import data as d
from bt import engine as eng


def m15(bars, start="2025-03-01 00:00"):
    """bars: list of (open, high, low, close, bb_mid, atr14)."""
    idx = pd.date_range(start, periods=len(bars), freq="15min", tz="UTC")
    df = pd.DataFrame(
        bars, columns=["open", "high", "low", "close", "bb_mid", "atr14"],
        index=idx, dtype=float,
    )
    df["volume"] = 1.0
    return df


def h1(closes, ema, adx, start="2025-02-28 20:00"):
    """Scalar ema/adx are broadcast; covers the 15m range incl. prior evening."""
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes,
         "volume": 1.0,
         "ema200": np.broadcast_to(np.asarray(ema, float), n),
         "adx14": np.broadcast_to(np.asarray(adx, float), n)},
        index=idx,
    )


GOOD1H = h1([100.0] * 12, ema=50.0, adx=30.0)          # filter always passes

# reusable bar shapes: (o, h, l, c, bb_mid, atr)
NEUTRAL = (100.0, 100.5, 99.5, 100.0, 90.0, 2.0)      # low 99.5 > bb 90: no setup
SETUP = (100.0, 101.0, 99.0, 101.0, 100.0, 2.0)       # low 99 <= 100 < close 101
ENTRY = (100.0, 101.0, 99.0, 100.5, 90.0, 2.0)        # plain candle, no setup
STOPBAR = (100.0, 100.5, 96.0, 99.0, 90.0, 2.0)       # dips below stop 97.05


def run(bars, d1h=GOOD1H, cfg=None, start=None):
    df = m15(bars)
    return df, eng.run(df, d1h, start or df.index[0], cfg or eng.Config())


# ---- entries, stops, targets ----------------------------------------------


def test_basic_stop_trade_math():
    df, r = run([NEUTRAL, SETUP, ENTRY, STOPBAR])
    assert r.counters["entries"] == 1 and len(r.trades) == 1
    tr = r.trades.iloc[0]
    assert tr.entry_time == df.index[2]
    assert tr.entry_fill == pytest.approx(100.05)          # 100 * 1.0005
    assert tr.qty == pytest.approx(50.0 / 3.0)             # 0.5% of 10k / (1.5*2)
    assert tr.stop == pytest.approx(97.05)
    assert tr.target == pytest.approx(106.05)
    assert tr.reason == "stop"
    assert tr.exit_raw == pytest.approx(97.05)
    assert tr.exit_fill == pytest.approx(97.05 * 0.9995)
    assert tr.gross_pnl == pytest.approx(-49.1667, abs=1e-3)
    assert tr.net_pnl == pytest.approx(-54.093, abs=1e-3)
    assert tr.risk == pytest.approx(50.0)
    assert tr.r_gross == pytest.approx(-0.9833, abs=1e-3)
    assert tr.r_net == pytest.approx(-1.0819, abs=1e-3)
    assert tr.costs == pytest.approx(4.927, abs=1e-3)


def test_target_exit():
    bars = [NEUTRAL, SETUP, ENTRY, (101.0, 107.0, 100.0, 106.0, 90.0, 2.0)]
    _, r = run(bars)
    tr = r.trades.iloc[0]
    assert tr.reason == "target"
    assert tr.exit_raw == pytest.approx(106.05)
    assert tr.exit_fill == pytest.approx(106.05 * 0.9995)


def test_gap_through_stop_fills_worse():
    bars = [NEUTRAL, SETUP, ENTRY, (95.0, 96.0, 94.0, 95.5, 90.0, 2.0)]
    _, r = run(bars)
    tr = r.trades.iloc[0]
    assert tr.reason == "stop"
    assert tr.exit_raw == pytest.approx(95.0)              # the open, below stop
    assert tr.exit_fill == pytest.approx(95.0 * 0.9995)


def test_gap_above_target_fills_better():
    bars = [NEUTRAL, SETUP, ENTRY, (108.0, 109.0, 107.5, 108.5, 90.0, 2.0)]
    _, r = run(bars)
    tr = r.trades.iloc[0]
    assert tr.reason == "target"
    assert tr.exit_raw == pytest.approx(108.0)             # favourable gap fill


def test_both_hit_same_candle_stop_first():
    bars = [NEUTRAL, SETUP, ENTRY, (100.0, 110.0, 90.0, 105.0, 90.0, 2.0)]
    _, r = run(bars)
    tr = r.trades.iloc[0]
    assert tr.reason == "stop"
    assert tr.exit_raw == pytest.approx(97.05)


def test_exit_on_entry_candle():
    bars = [NEUTRAL, SETUP, (100.0, 102.0, 96.0, 99.0, 100.0, 2.0)]
    _, r = run(bars)
    tr = r.trades.iloc[0]
    assert tr.reason == "stop"
    assert tr.exit_time == tr.entry_time


def test_end_of_data_force_close():
    bars = [NEUTRAL, SETUP, ENTRY, NEUTRAL]
    _, r = run(bars)
    tr = r.trades.iloc[0]
    assert tr.reason == "end_of_data"
    assert tr.exit_raw == pytest.approx(100.0)
    assert tr.exit_time == r.equity.index[-1]


# ---- setup / filter conditions ---------------------------------------------


def test_setup_needs_touch_and_reclaim():
    no_touch = (100.0, 101.0, 99.0, 101.0, 98.0, 2.0)      # low 99 > bb 98
    no_reclaim = (100.0, 101.0, 99.0, 100.0, 100.0, 2.0)   # close == bb, not >
    _, r = run([NEUTRAL, no_touch, ENTRY, no_reclaim, ENTRY])
    assert r.counters["setups"] == 0 and len(r.trades) == 0


def test_filter_requires_adx_and_ema():
    _, r = run([NEUTRAL, SETUP, ENTRY, STOPBAR],
               d1h=h1([100.0] * 12, ema=50.0, adx=20.0))   # adx too low
    assert r.counters["setups"] == 1 and r.counters["signals"] == 0
    assert len(r.trades) == 0

    _, r = run([NEUTRAL, SETUP, ENTRY, STOPBAR],
               d1h=h1([100.0] * 12, ema=200.0, adx=30.0))  # close < ema200
    assert len(r.trades) == 0


def test_no_closed_1h_candle_no_trade():
    # 1h frame starts after the 15m bars -> fpos = -1 for every candle
    late = h1([100.0] * 4, ema=50.0, adx=30.0, start="2025-03-05 00:00")
    _, r = run([NEUTRAL, SETUP, ENTRY, STOPBAR], d1h=late)
    assert len(r.trades) == 0


# ---- sizing -----------------------------------------------------------------


def test_notional_cap():
    # atr tiny -> risk-based qty would need notional ~33k > equity 10k
    tiny_atr = (100.0, 101.0, 99.0, 101.0, 100.0, 0.1)
    _, r = run([NEUTRAL, tiny_atr, ENTRY, NEUTRAL])
    tr = r.trades.iloc[0]
    assert tr.capped and r.counters["capped"] == 1
    expected_qty = 10_000.0 / (100.05 * 1.001)
    assert tr.qty == pytest.approx(expected_qty)
    assert tr.qty * tr.entry_fill <= 10_000.0
    assert tr.risk == pytest.approx(expected_qty * 0.15)   # qty * stop_dist


def test_zero_or_missing_atr_blocks_setup():
    bad = (100.0, 101.0, 99.0, 101.0, 100.0, 0.0)
    nanbb = (100.0, 101.0, 99.0, 101.0, np.nan, 2.0)
    _, r = run([NEUTRAL, bad, ENTRY, nanbb, ENTRY])
    assert r.counters["setups"] == 0 and len(r.trades) == 0


# ---- one position / halts ---------------------------------------------------


def test_one_position_at_a_time():
    setup2 = (100.0, 102.0, 99.0, 101.0, 100.0, 2.0)  # setup-like while holding
    _, r = run([NEUTRAL, SETUP, setup2, STOPBAR, SETUP, ENTRY])
    # setup at idx2 is blocked (position open); setup at idx4 enters after exit
    assert r.counters["entries"] == 2
    assert r.counters["blocked_position"] == 1
    assert len(r.trades) == 2


def test_daily_loss_halt_blocks_until_next_day():
    cfg = eng.Config(daily_loss_frac=0.003)  # one ~0.54% loss trips a 0.3% limit
    bars = [NEUTRAL, SETUP, ENTRY, STOPBAR, SETUP, NEUTRAL]
    bars += [NEUTRAL] * 90                            # rest of day 1
    bars += [NEUTRAL, NEUTRAL, SETUP, ENTRY, NEUTRAL]  # day 2
    df = m15(bars)
    _, r = run(bars, cfg=cfg)
    assert r.counters["blocked_halt"] == 1
    assert r.counters["entries"] == 2
    assert r.trades.iloc[0].reason == "stop"
    assert r.trades.iloc[1].entry_time == df.index[99]
    assert r.trades.iloc[1].entry_time.day == 2


# ---- look-ahead -------------------------------------------------------------


def test_decisions_use_only_closed_candles():
    bars = [NEUTRAL, SETUP, ENTRY, STOPBAR, SETUP, ENTRY, STOPBAR]
    df, r = run(bars)
    for tr in r.trades.itertuples():
        # the 1h candle consulted must have closed by the setup's close time
        assert tr.filter_1h_time + pd.Timedelta(hours=1) <= (
            tr.setup_time + pd.Timedelta(minutes=15)
        )
        # entry is exactly the next candle after the setup
        loc = df.index.get_loc(tr.setup_time)
        assert tr.entry_time == df.index[loc + 1]


def test_truncation_does_not_change_past():
    full = [NEUTRAL, SETUP, ENTRY, STOPBAR, SETUP, ENTRY, STOPBAR]
    df_full, r_full = run(full)
    df_cut, r_cut = run(full[:3])  # truncate at first trade's entry candle
    a, b = r_full.trades.iloc[0], r_cut.trades.iloc[0]
    for col in ("setup_time", "entry_time", "entry_fill", "qty", "stop", "target"):
        assert a[col] == b[col]
    assert b.reason == "end_of_data"  # exit candle no longer exists


def test_trade_start_gates_setups():
    bars = [NEUTRAL, SETUP, ENTRY, NEUTRAL, SETUP, NEUTRAL]
    df = m15(bars)
    start = df.index[2]
    _, r = run(bars, start=start)
    # setup at idx1 (< start) ignored; setup at idx4 taken
    assert r.counters["setups"] == 1
    assert r.trades.iloc[0].setup_time == df.index[4]
    assert r.equity.index[0] == start


def test_dev_slice_feeds_engine_only_dev_candles():
    # candle grid crossing the pinned holdout boundary
    bars = [NEUTRAL, SETUP, ENTRY, STOPBAR] * 10
    df = m15(bars, start="2026-05-31 20:00")
    d1h = h1([100.0] * 60, ema=50.0, adx=30.0, start="2026-05-30 00:00")
    dev15 = d.slice_for_run(df, holdout=False)
    dev1h = d.slice_for_run(d1h, holdout=False)
    r = eng.run(dev15, dev1h, d.DEV_START, eng.Config())
    assert r.equity.index.max() < d.HOLDOUT_START
    assert (r.trades["exit_time"] < d.HOLDOUT_START).all()
    assert len(r.trades) > 0
