"""Backtest engine: sequential event loop over 15m candles.

Rules (long only, one position at a time):
  filter : the last CLOSED 1h candle (close_time <= decision time) has
           close > ema200 and adx14 > 25
  setup  : 15m candle low <= bb_mid and close > bb_mid
  entry  : open of the next 15m candle, market buy
  stop   : entry_fill - stop_mult * atr14(setup candle)
  target : entry_fill + rr * stop distance
  exits  : evaluated on every candle including the entry candle. If a candle
           opens beyond a level it fills at the open (worse through the stop,
           better through the target). If stop and target are both inside
           one candle's range, the stop is assumed hit first.
  costs  : every fill takes adverse slippage; fee on notional, both sides.
  risk   : risk_frac of equity per trade; notional capped at equity (the cap
           also covers the entry fee, so leverage is impossible).
  halt   : once the day's realised PnL <= -daily_loss_frac * day-start
           equity (UTC days), no new entries until the next UTC day.

Look-ahead: the decision for candle i is taken at its close and uses only
row i of the 15m frame plus the 1h row whose close time <= that decision
time. A candle with open_time t is closed at t + timeframe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Config:
    fee: float = 0.001          # per side, on notional
    slip: float = 0.0005        # per side, adverse
    risk_frac: float = 0.005    # fraction of equity risked per trade
    daily_loss_frac: float = 0.02
    start_equity: float = 10_000.0
    stop_mult: float = 1.5      # stop distance = stop_mult * atr14
    rr: float = 2.0             # target = entry + rr * stop distance
    adx_min: float = 25.0


@dataclass
class Result:
    trades: pd.DataFrame
    equity: pd.Series           # mark-to-market at each 15m close, from trade_start
    counters: dict
    config: Config


TRADE_COLS = [
    "setup_time", "filter_1h_time", "entry_time", "exit_time",
    "entry_raw", "entry_fill", "exit_raw", "exit_fill",
    "qty", "stop", "target", "stop_dist", "atr14", "risk", "equity_before",
    "gross_pnl", "net_pnl", "costs", "r_gross", "r_net",
    "reason", "capped",
]


def run(
    d15: pd.DataFrame,
    d1h: pd.DataFrame,
    trade_start: pd.Timestamp,
    cfg: Config | None = None,
) -> Result:
    """d15 must carry bb_mid + atr14; d1h must carry ema200 + adx14.

    Only candles with open_time >= trade_start may generate trades; all of
    them still mark the equity curve.
    """
    cfg = cfg or Config()

    idx15 = d15.index  # tz-aware DatetimeIndex; Timestamps flow into trades
    o = d15["open"].to_numpy(dtype=float)
    h = d15["high"].to_numpy(dtype=float)
    l = d15["low"].to_numpy(dtype=float)
    c = d15["close"].to_numpy(dtype=float)
    bb = d15["bb_mid"].to_numpy(dtype=float)
    at = d15["atr14"].to_numpy(dtype=float)

    idx1h = d1h.index
    c1 = d1h["close"].to_numpy(dtype=float)
    e1 = d1h["ema200"].to_numpy(dtype=float)
    a1 = d1h["adx14"].to_numpy(dtype=float)

    # For each 15m candle, index of the last 1h candle closed by decision time.
    cutoffs = idx15 - pd.Timedelta(minutes=45)
    fpos = idx1h.searchsorted(cutoffs, side="right") - 1
    cash = cfg.start_equity
    pos: dict | None = None
    pending = -1  # setup-candle index; entry executes at next candle's open

    trades: list[dict] = []
    eq_idx, eq_val = [], []
    counters = dict(setups=0, signals=0, entries=0, capped=0,
                    blocked_halt=0, blocked_position=0)

    day_key = None
    day_start_eq = cfg.start_equity
    day_pnl = 0.0

    for i in range(len(d15)):
        t = idx15[i]
        if t < trade_start:
            continue

        dk = t.floor("D")
        if dk != day_key:
            day_key = dk
            day_start_eq = cash + (pos["qty"] * o[i] if pos else 0.0)
            day_pnl = 0.0
        halted = day_pnl <= -cfg.daily_loss_frac * day_start_eq

        # 1) execute a pending entry at this candle's open
        if pending >= 0:
            k = pending
            pending = -1
            if halted:
                counters["blocked_halt"] += 1
            else:
                entry_raw = o[i]
                fill = entry_raw * (1 + cfg.slip)
                stop_dist = cfg.stop_mult * at[k]
                qty = cfg.risk_frac * cash / stop_dist
                qty_cap = cash / (fill * (1 + cfg.fee))
                capped = qty > qty_cap
                if capped:
                    qty = qty_cap
                    counters["capped"] += 1
                debit = qty * fill * (1 + cfg.fee)
                cash -= debit
                pos = {
                    "setup_time": idx15[k],
                    "filter_1h_time": idx1h[fpos[k]],
                    "entry_time": t, "entry_raw": entry_raw, "entry_fill": fill,
                    "qty": qty, "stop": fill - stop_dist,
                    "target": fill + cfg.rr * stop_dist,
                    "stop_dist": stop_dist, "atr14": at[k],
                    "risk": qty * stop_dist, "debit": debit, "capped": capped,
                    "equity_before": cash + debit,
                }
                counters["entries"] += 1

        # 2) manage exits (entry candle included: open can't be beyond levels)
        if pos is not None:
            raw = reason = None
            if o[i] <= pos["stop"]:
                raw, reason = o[i], "stop"
            elif o[i] >= pos["target"]:
                raw, reason = o[i], "target"
            elif l[i] <= pos["stop"]:
                raw, reason = pos["stop"], "stop"
            elif h[i] >= pos["target"]:
                raw, reason = pos["target"], "target"
            if raw is not None:
                fill = raw * (1 - cfg.slip)
                proceeds = pos["qty"] * fill * (1 - cfg.fee)
                cash += proceeds
                net = proceeds - pos["debit"]
                gross = pos["qty"] * (raw - pos["entry_raw"])
                day_pnl += net
                trades.append({
                    "setup_time": pos["setup_time"],
                    "filter_1h_time": pos["filter_1h_time"],
                    "entry_time": pos["entry_time"],
                    "exit_time": t,
                    "entry_raw": pos["entry_raw"], "entry_fill": pos["entry_fill"],
                    "exit_raw": raw, "exit_fill": fill,
                    "qty": pos["qty"], "stop": pos["stop"], "target": pos["target"],
                    "stop_dist": pos["stop_dist"], "atr14": pos["atr14"],
                    "risk": pos["risk"], "equity_before": pos["equity_before"],
                    "gross_pnl": gross, "net_pnl": net,
                    "costs": gross - net,
                    "r_gross": gross / pos["risk"], "r_net": net / pos["risk"],
                    "reason": reason, "capped": pos["capped"],
                })
                pos = None

        # 3) mark equity at this candle's close
        eq_idx.append(t)
        eq_val.append(cash + (pos["qty"] * c[i] if pos else 0.0))

        # 4) setup detection at this candle's close (decision for next candle)
        if np.isnan(bb[i]) or np.isnan(at[i]) or at[i] <= 0:
            continue
        if not (l[i] <= bb[i] and c[i] > bb[i]):
            continue
        counters["setups"] += 1
        if pos is not None:
            counters["blocked_position"] += 1
            continue
        j = fpos[i]
        if j < 0:
            continue
        if np.isnan(e1[j]) or np.isnan(a1[j]):
            continue
        if c1[j] > e1[j] and a1[j] > cfg.adx_min:
            counters["signals"] += 1
            pending = i

    # force-close any position left open at the last candle
    if pos is not None:
        raw = c[-1]
        fill = raw * (1 - cfg.slip)
        proceeds = pos["qty"] * fill * (1 - cfg.fee)
        cash += proceeds
        net = proceeds - pos["debit"]
        gross = pos["qty"] * (raw - pos["entry_raw"])
        trades.append({
            "setup_time": pos["setup_time"], "filter_1h_time": pos["filter_1h_time"],
            "entry_time": pos["entry_time"], "exit_time": idx15[-1],
            "entry_raw": pos["entry_raw"], "entry_fill": pos["entry_fill"],
            "exit_raw": raw, "exit_fill": fill,
            "qty": pos["qty"], "stop": pos["stop"], "target": pos["target"],
            "stop_dist": pos["stop_dist"], "atr14": pos["atr14"],
            "risk": pos["risk"], "equity_before": pos["equity_before"],
            "gross_pnl": gross, "net_pnl": net,
            "costs": gross - net, "r_gross": gross / pos["risk"],
            "r_net": net / pos["risk"], "reason": "end_of_data",
            "capped": pos["capped"],
        })

    return Result(
        trades=pd.DataFrame(trades, columns=TRADE_COLS),
        equity=pd.Series(eq_val, index=pd.DatetimeIndex(eq_idx), name="equity"),
        counters=counters,
        config=cfg,
    )
