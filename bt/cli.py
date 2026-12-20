"""Command line entry point.

    python -m bt.cli                 backtest the dev window (2024-12-01 -> 2026-06-01)
    python -m bt.cli --holdout       LOCKED holdout (2026-06-01 -> 2026-12-01)
    python -m bt.cli --fee 0.001 --slip 0.0005 --equity 10000
    python -m bt.cli --symbol ETH/USDT   (downloads that pair on first use)

Without --holdout, no candle from 2026-06-01 onward reaches the engine,
the metrics, or the buy-and-hold comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import data as d
from . import engine as eng
from . import indicators as ind
from . import metrics as mt


def run_pipeline(
    symbol: str,
    holdout: bool,
    cfg: eng.Config,
    cache_dir="data",
    refresh: bool = False,
    exchange=None,
) -> tuple[eng.Result, dict, dict, list]:
    """Load -> slice -> indicators -> engine -> stats. Returns
    (result, stats, buy_and_hold, data_reports)."""
    reports = []
    sliced = {}
    for tf in ("15m", "1h"):
        df, rep = d.get_candles(tf, cache_dir=cache_dir, refresh=refresh,
                                exchange=exchange, symbol=symbol)
        reports.append(rep)
        sliced[tf] = d.slice_for_run(df, holdout=holdout)

    d15, d1h = ind.prepare(sliced["15m"], sliced["1h"])
    start = d.trade_start(holdout)
    res = eng.run(d15, d1h, start, cfg)
    stats = mt.summarize(res)
    bh = mt.buy_and_hold(sliced["15m"].loc[sliced["15m"].index >= start], cfg)
    return res, stats, bh, reports


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="bt", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", action="store_true",
                   help="run the locked 2026-06-01..2026-12-01 window")
    p.add_argument("--symbol", default=d.SYMBOL)
    p.add_argument("--fee", type=float, default=eng.Config.fee)
    p.add_argument("--slip", type=float, default=eng.Config.slip)
    p.add_argument("--equity", type=float, default=eng.Config.start_equity)
    p.add_argument("--cache-dir", default="data")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--refresh", action="store_true", help="re-download candles")
    args = p.parse_args(argv)

    cfg = eng.Config(fee=args.fee, slip=args.slip, start_equity=args.equity)
    res, stats, bh, reports = run_pipeline(
        args.symbol, args.holdout, cfg, args.cache_dir, args.refresh
    )

    label = ("holdout 2026-06-01 -> 2026-12-01" if args.holdout
             else "dev 2024-12-01 -> 2026-06-01")
    for rep in reports:
        print(d.format_report(rep), "\n")
    print(mt.format_report(res, stats, bh, label, args.symbol))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.symbol.replace('/', '').lower()}_{'holdout' if args.holdout else 'dev'}"
    trades_path = out / f"{tag}_trades.csv"
    equity_path = out / f"{tag}_equity.csv"
    res.trades.to_csv(trades_path, index=False)
    res.equity.to_csv(equity_path, header=True)
    print(f"\nwrote {trades_path}  ({len(res.trades)} trades)")
    print(f"wrote {equity_path}")


if __name__ == "__main__":
    main()
