# Honest backtester for a rule-based BTC/USDT strategy

A backtesting harness built to answer one question rigorously: **does this
strategy make money after costs?** Public Binance data only — no API keys,
no order placement, no ML.

Most backtests lie in boring ways: look-ahead bias, ignored fees, parameters
tuned until the equity curve looks nice. This one was engineered to *fail
honestly* — pinned windows, a locked holdout, structural no-look-ahead, and
full cost modeling.

## The verdict (dev window, 18 months, 497 trades)

| metric                    | before costs | after costs |
|---------------------------|-------------:|------------:|
| average R per trade       |      −0.058R |  **−0.858R** |
| win rate                  |       27.0%  |      26.8%   |
| profit factor             |        0.90  |      0.34    |
| total PnL on $10k         |      −$654   |   **−$7,836**|
| breakeven win rate (net)  |              | 51.5% needed |
| avg round-trip cost       |              |     0.800R   |
| max drawdown              |              |     78.5%    |
| **buy & hold, same window**  |           |   **−23.8%** |

A plausible-sounding mean-reversion entry (Bollinger-mid tap inside an
EMA200+ADX regime filter) had roughly *zero* edge before costs — and costs
(~0.8R per round trip, because tight stops force near-full-equity
notional) made it decisively negative. Finding that out cost nothing;
finding out live would have cost ~78% of the account. The 6-month holdout
remains locked and untouched — a negative this size doesn't need it.

## The strategy under test (long only, one position at a time)

- **Filter**: last *closed* 1h candle has `close > EMA(200)` and `ADX(14) > 25`
- **Setup**: 15m candle's `low` touches the Bollinger mid-band (SMA 20, ±2σ)
  and it closes above it
- **Entry**: open of the next 15m candle
- **Stop**: `entry − 1.5 × ATR(14)` (ATR from the setup candle)
- **Target**: `entry + 2 × stop distance`

## Why this backtest can be trusted

- **No look-ahead** — decisions only consume candles closed at decision
  time, and it's *tested*: truncating the data after a decision provably
  cannot change that decision.
- **Locked holdout** — `slice_for_run` makes it structurally impossible
  for a dev run to load candles ≥ 2026-06-01; the engine, metrics and the
  buy-and-hold benchmark all receive the sliced frames. Also tested.
- **No tuning** — parameters were specified once and never optimized.
- **Realistic fills** — adverse slippage and fees on every fill; gaps
  through the stop fill at the worse price; a candle hitting both levels
  assumes the stop hit first; sizing respects a hard no-leverage cap
  (position notional + entry fee ≤ equity).
- **Data integrity** — gaps, duplicates, off-grid and unclosed candles are
  reported, never silently filled.
- **Independent verification** — ATR/ADX are checked in tests against a
  second, from-scratch implementation of Wilder's method; fill and cost
  accounting is verified to the cent.

## Methodology

Pinned UTC windows (the split never moves between runs):

| window  | range (end exclusive)      | use |
|---------|----------------------------|-----|
| lead-in | 2024-09-01 → 2024-12-01    | indicator warm-up only |
| dev     | 2024-12-01 → 2026-06-01    | development (default) |
| holdout | 2026-06-01 → 2026-12-01    | locked behind `--holdout` |

Other assumptions: `R` = PnL ÷ *actual* risk taken (`qty × stop distance`);
daily-loss halt measured on realized PnL vs day-start equity (UTC days);
a leftover position is force-closed at the last candle's close.

## Run it

```bat
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m bt.data              :: download + cache candles, integrity report
.venv\Scripts\python -m pytest               :: 57 tests
.venv\Scripts\python -m bt.cli               :: dev-window backtest + report
.venv\Scripts\python -m bt.cli --holdout     :: locked holdout (deliberately opt-in)
```

Options: `--symbol ETH/USDT`, `--fee`, `--slip`, `--equity`, `--refresh`.
Outputs: printed report, `out/<symbol>_<window>_trades.csv`,
`out/<symbol>_<window>_equity.csv`.

Python 3.11+ (developed on 3.14). Pinned: ccxt 4.5.97, pandas 3.1.2, pytest 9.2.0.

## Architecture

```
bt/data.py        paginated download, cleaning, CSV cache, integrity report,
                  window slicing (the holdout lock lives here)
bt/indicators.py  EMA / SMA / Bollinger / ATR / ADX — causal transforms,
                  Wilder smoothing with SMA seeding
bt/engine.py      sequential event loop: pending-entry state machine, fill
                  & gap logic, costs, sizing, daily-loss circuit breaker
bt/metrics.py     statistics + report formatting
bt/cli.py         entry point
tests/            57 tests: data integrity, indicators (incl. independent
                  reference), fills, costs, sizing, look-ahead, halts, metrics
data/             cached candles        out/   trade + equity CSVs
```

## What I'd do differently next

The verdict traced to structure, not luck: 68.6% of entries hit the
notional cap, so 0.3% round-trip costs landed on ~equity-sized positions
against ~0.4% risk — costs ate 0.8R per trade. A viable iteration would
trade *slower* (4h/daily candles, wider stops, ~50 trades/year) where the
same cost model is nearly free. The pipeline is symbol-agnostic
(`--symbol`) and timeframe-extensible, so that's a configuration change,
not a rewrite. The signal layer also separates cleanly for a live runner
(Binance spot via ccxt, exchange-resident OCO brackets for stop+target).
