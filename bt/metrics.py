"""Backtest statistics and report formatting.

All "cost" figures compare gross fills (raw prices) vs net fills (raw price
+/- slippage, then +/- fee on notional). R is per-trade PnL divided by the
ACTUAL risk taken: qty * stop distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Config, Result


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) == 0:
        return 0.0
    return float((1 - equity / equity.cummax()).max())


def profit_factor(wins: float, losses: float) -> float:
    if losses >= 0:
        return float("inf") if wins > 0 else np.nan
    return float(wins / abs(losses))


def buy_and_hold(d15: pd.DataFrame, cfg: Config) -> dict:
    """Same window and same costs: buy the first candle's open, value the
    position at the last close minus exit costs."""
    o0, cN = float(d15["open"].iloc[0]), float(d15["close"].iloc[-1])
    qty = cfg.start_equity / (o0 * (1 + cfg.slip) * (1 + cfg.fee))
    curve = qty * d15["close"]
    final = qty * cN * (1 - cfg.slip) * (1 - cfg.fee)
    return {
        "total_return": final / cfg.start_equity - 1,
        "max_dd": max_drawdown(curve),
        "first": d15.index[0],
        "last": d15.index[-1],
    }


def summarize(res: Result) -> dict:
    tr = res.trades
    s: dict = {"counters": dict(res.counters)}
    s["trades"] = len(tr)
    s["start_equity"] = res.config.start_equity
    s["end_equity"] = float(res.equity.iloc[-1]) if len(res.equity) else res.config.start_equity
    s["total_return"] = s["end_equity"] / s["start_equity"] - 1
    s["max_dd"] = max_drawdown(res.equity)
    s["candles"] = len(res.equity)

    if len(tr) == 0:
        s.update(win_rate=np.nan, win_rate_gross=np.nan, avg_r_gross=np.nan,
                 avg_r_net=np.nan, avg_cost_r=np.nan, pf_net=np.nan,
                 pf_gross=np.nan, breakeven_wr=np.nan, avg_risk=np.nan,
                 avg_risk_pct=np.nan, total_net=0.0, total_gross=0.0,
                 capped_frac=0.0, reasons={})
        return s

    wn = tr[tr.net_pnl > 0]
    ln = tr[tr.net_pnl <= 0]
    wg = tr[tr.gross_pnl > 0]
    lg = tr[tr.gross_pnl <= 0]
    s["win_rate"] = len(wn) / len(tr)
    s["win_rate_gross"] = len(wg) / len(tr)
    s["avg_r_gross"] = float(tr.r_gross.mean())
    s["avg_r_net"] = float(tr.r_net.mean())
    s["avg_cost_r"] = float((tr.r_gross - tr.r_net).mean())
    s["pf_net"] = profit_factor(wn.net_pnl.sum(), ln.net_pnl.sum())
    s["pf_gross"] = profit_factor(wg.gross_pnl.sum(), lg.gross_pnl.sum())
    aw = float(wn.net_pnl.mean()) if len(wn) else 0.0
    al = float(ln.net_pnl.mean()) if len(ln) else 0.0
    s["breakeven_wr"] = (-al / (aw - al)) if (aw - al) > 0 else np.nan
    s["avg_risk"] = float(tr.risk.mean())
    s["avg_risk_pct"] = float((tr.risk / tr.equity_before).mean())
    s["total_net"] = float(tr.net_pnl.sum())
    s["total_gross"] = float(tr.gross_pnl.sum())
    s["reasons"] = tr.reason.value_counts().to_dict()
    s["capped_frac"] = float(tr.capped.mean())
    return s


def _pct(x, digits=2) -> str:
    return "n/a" if x != x else f"{x * 100:.{digits}f}%"  # NaN-safe


def _r(x) -> str:
    return "n/a" if x != x else f"{x:+.3f}R"


def _pf(x) -> str:
    if x != x:
        return "n/a"
    return "inf" if np.isinf(x) else f"{x:.2f}"


def format_report(
    res: Result,
    s: dict,
    bh: dict,
    window_label: str,
    symbol: str,
) -> str:
    c = s["counters"]
    cfg = res.config
    L = []
    L.append("=" * 64)
    L.append(f"BACKTEST  {symbol}   window: {window_label}")
    L.append(
        f"fee {cfg.fee * 100:.2f}%/side   slip {cfg.slip * 100:.2f}%/side   "
        f"risk {cfg.risk_frac * 100:.2f}%/trade   daily halt -{cfg.daily_loss_frac * 100:.0f}%   "
        f"start equity ${cfg.start_equity:,.0f}"
    )
    L.append("=" * 64)

    L.append("ACTIVITY")
    L.append(f"  15m candles in window            {s['candles']:>8,}")
    L.append(f"  setups (touch + reclaim)         {c.get('setups', 0):>8,}")
    L.append(f"  signals (setup + 1h filter)      {c.get('signals', 0):>8,}")
    L.append(f"  entries                          {c.get('entries', 0):>8,}")
    L.append(f"  blocked: in position             {c.get('blocked_position', 0):>8,}")
    L.append(f"  blocked: daily-loss halt         {c.get('blocked_halt', 0):>8,}")
    L.append(
        f"  notional-capped entries          {c.get('capped', 0):>8,}"
        f"  ({_pct(s['capped_frac'], 1)} of trades)"
    )
    L.append(
        f"  avg actual risk per trade        ${s['avg_risk']:>8,.2f}"
        f"  ({_pct(s['avg_risk_pct'])} of equity)"
        if s["avg_risk"] == s["avg_risk"] else "  avg actual risk per trade            n/a"
    )
    L.append("")

    L.append(f"TRADES (n={s['trades']})              before costs   after costs")
    L.append(f"  win rate                       {_pct(s['win_rate_gross']):>10}   {_pct(s['win_rate']):>11}")
    L.append(f"  avg R                          {_r(s['avg_r_gross']):>10}   {_r(s['avg_r_net']):>11}")
    L.append(f"  total PnL                      ${s['total_gross']:>9,.2f}   ${s['total_net']:>10,.2f}")
    L.append(f"  profit factor                  {_pf(s['pf_gross']):>10}   {_pf(s['pf_net']):>11}")
    L.append(f"  avg round-trip cost                  {s['avg_cost_r']:>10.3f} R"
             if s["avg_cost_r"] == s["avg_cost_r"] else "  avg round-trip cost                       n/a")
    L.append(f"  breakeven win rate (net)             {_pct(s['breakeven_wr']):>10}")
    if s["reasons"]:
        L.append("  exits: " + "   ".join(f"{k} {v}" for k, v in s["reasons"].items()))
    L.append("")

    L.append("EQUITY")
    L.append(f"  start ${s['start_equity']:,.2f} -> end ${s['end_equity']:,.2f}"
             f"   (total return {_pct(s['total_return'])})")
    L.append(f"  max drawdown                   {_pct(s['max_dd'])}")
    L.append("")

    L.append("BUY & HOLD (same window, same costs)")
    L.append(f"  {bh['first']} -> {bh['last']}")
    L.append(f"  total return {_pct(bh['total_return'])}   max drawdown {_pct(bh['max_dd'])}")
    return "\n".join(L)
