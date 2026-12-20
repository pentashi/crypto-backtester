"""Tests for bt.metrics: stats math, buy-and-hold, breakeven win rate."""

import numpy as np
import pandas as pd
import pytest

from bt import engine as eng
from bt import metrics as mt


def mk_result(trades_rows, equity_vals, cfg=None, counters=None):
    idx = pd.date_range("2025-03-01", periods=len(equity_vals), freq="15min", tz="UTC")
    trades = pd.DataFrame(trades_rows, columns=eng.TRADE_COLS)
    equity = pd.Series(equity_vals, index=idx, name="equity")
    return eng.Result(trades=trades, equity=equity,
                      counters=counters or {}, config=cfg or eng.Config())


def trade(r_gross, r_net, gross, net, risk=100.0, equity_before=10_000.0,
            reason="stop", capped=False):
    ts = pd.Timestamp("2025-03-01", tz="UTC")
    return dict(setup_time=ts, filter_1h_time=ts, entry_time=ts, exit_time=ts,
                entry_raw=100.0, entry_fill=100.0, exit_raw=100.0, exit_fill=100.0,
                qty=1.0, stop=99.0, target=102.0, stop_dist=1.0, atr14=1.0,
                risk=risk, equity_before=equity_before,
                gross_pnl=gross, net_pnl=net, costs=gross - net,
                r_gross=r_gross, r_net=r_net, reason=reason, capped=capped)


def test_summarize_math():
    res = mk_result(
        [trade(2.1, 2.0, 210, 200), trade(-1.0, -1.1, -100, -110),
         trade(1.1, 1.0, 110, 100)],
        [10000, 10200, 10090, 10190],
    )
    s = mt.summarize(res)
    assert s["trades"] == 3
    assert s["win_rate"] == pytest.approx(2 / 3)
    assert s["avg_r_gross"] == pytest.approx((2.1 - 1.0 + 1.1) / 3)
    assert s["avg_r_net"] == pytest.approx((2.0 - 1.1 + 1.0) / 3)
    assert s["avg_cost_r"] == pytest.approx(0.1)
    assert s["pf_net"] == pytest.approx(300 / 110)
    # breakeven: aw=150, al=-110 -> 110/260
    assert s["breakeven_wr"] == pytest.approx(110 / 260)
    assert s["avg_risk_pct"] == pytest.approx(0.01)
    assert s["total_net"] == pytest.approx(190)


def test_win_rate_differs_gross_vs_net():
    # gross winner that costs push into a net loss
    res = mk_result(
        [trade(0.05, -0.05, 5, -5), trade(-1.0, -1.1, -100, -110)],
        [10000, 9995, 9885],
    )
    s = mt.summarize(res)
    assert s["win_rate_gross"] == pytest.approx(0.5)
    assert s["win_rate"] == pytest.approx(0.0)


def test_max_drawdown():
    assert mt.max_drawdown(pd.Series([100, 120, 90, 110, 60])) == pytest.approx(0.5)


def test_empty_trades():
    res = mk_result([], [10000, 10000])
    s = mt.summarize(res)
    assert s["trades"] == 0 and np.isnan(s["win_rate"]) and np.isnan(s["pf_net"])
    assert s["total_return"] == pytest.approx(0.0)


def test_profit_factor_edge_cases():
    assert mt.profit_factor(100.0, 0.0) == float("inf")
    assert np.isnan(mt.profit_factor(0.0, 0.0))
    assert mt.profit_factor(50.0, -100.0) == pytest.approx(0.5)


def test_buy_and_hold_math():
    idx = pd.date_range("2025-03-01", periods=3, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": [100.0, 100.0, 200.0], "high": 100.0,
                       "low": 100.0, "close": [100.0, 100.0, 200.0],
                       "volume": 1.0}, index=idx)
    bh = mt.buy_and_hold(df, eng.Config(fee=0.0, slip=0.0, start_equity=1000))
    assert bh["total_return"] == pytest.approx(1.0)  # price doubled
    bh = mt.buy_and_hold(df, eng.Config(fee=0.001, slip=0.0, start_equity=1000))
    expected = (2.0 / 1.001) * (1 - 0.001) - 1        # notional+fee in, fee out
    assert bh["total_return"] == pytest.approx(expected)
