"""Download, cache and validate Binance spot OHLCV candles for BTC/USDT.

Public market data only -- no API keys are used anywhere in this project.

Pinned window (never moves between runs):
    lead-in   2024-09-01 .. 2024-12-01   indicator warm-up only, no trades
    dev       2024-12-01 .. 2026-06-01   strategy development window
    holdout   2026-06-01 .. 2026-12-01   locked behind --holdout (end exclusive)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import ccxt
import pandas as pd

SYMBOL = "BTC/USDT"

FETCH_START = pd.Timestamp("2024-09-01", tz="UTC")
DEV_START = pd.Timestamp("2024-12-01", tz="UTC")
HOLDOUT_START = pd.Timestamp("2026-06-01", tz="UTC")
DATA_END = pd.Timestamp("2026-12-01", tz="UTC")

TF_SECONDS = {"15m": 900, "1h": 3600}
TF_MS = {k: v * 1000 for k, v in TF_SECONDS.items()}
TF_FREQ = {"15m": "15min", "1h": "1h"}

OHLCV = ["open", "high", "low", "close", "volume"]
RAW_COLS = ["open_time_ms", *OHLCV]


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


@dataclass
class DataReport:
    """Integrity report for one candle set. Gaps/dups are reported, not fixed."""

    symbol: str
    timeframe: str
    source: str  # "fetch" | "cache" | "raw"
    rows: int = 0
    first: pd.Timestamp | None = None
    last: pd.Timestamp | None = None
    expected_rows: int = 0
    missing: pd.DatetimeIndex = field(
        default_factory=lambda: pd.DatetimeIndex([], tz="UTC")
    )
    duplicate_rows: int = 0
    duplicate_times: pd.DatetimeIndex = field(
        default_factory=lambda: pd.DatetimeIndex([], tz="UTC")
    )
    off_grid: int = 0
    unclosed_dropped: int = 0
    out_of_range_dropped: int = 0

    @property
    def missing_count(self) -> int:
        return len(self.missing)


def fetch_ohlcv(
    symbol: str = SYMBOL,
    timeframe: str = "15m",
    start: pd.Timestamp = FETCH_START,
    end: pd.Timestamp = DATA_END,
    exchange=None,
    pause: float = 0.25,
    limit: int = 1000,
) -> pd.DataFrame:
    """Fetch raw klines over [start, end) by paginating fetch_ohlcv.

    Returns a DataFrame with columns RAW_COLS. May contain the still-open
    current candle, duplicates, or out-of-range rows -- always run clean()
    on the result.
    """
    ex = exchange or ccxt.binance()
    step = TF_MS[timeframe]
    since = _ms(start)
    end_ms = _ms(end)
    rows: list[list[float]] = []
    while since < end_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not batch:
            break
        rows.extend(r[:6] for r in batch if r[0] < end_ms)
        since = batch[-1][0] + step
        if since >= end_ms:
            break
        time.sleep(pause)
    return pd.DataFrame(rows, columns=RAW_COLS)


def clean(
    raw: pd.DataFrame,
    timeframe: str,
    start: pd.Timestamp = FETCH_START,
    end: pd.Timestamp = DATA_END,
    now: pd.Timestamp | None = None,
    symbol: str = SYMBOL,
) -> tuple[pd.DataFrame, DataReport]:
    """Drop unclosed and out-of-range candles; index by open_time (UTC).

    A candle is closed iff open_time + timeframe <= now. Duplicates are NOT
    removed here -- validate() reports and dedupes them.
    """
    rep = DataReport(symbol=symbol, timeframe=timeframe, source="raw")
    now_ms = _ms(now) if now is not None else int(time.time() * 1000)
    tf = TF_MS[timeframe]
    if raw.empty:
        df = pd.DataFrame(columns=OHLCV, dtype=float)
        df.index = pd.DatetimeIndex([], name="open_time", tz="UTC")
        return df, rep

    r = raw.dropna(subset=["open_time_ms"]).copy()
    r["open_time_ms"] = r["open_time_ms"].astype("int64")

    closed = r["open_time_ms"] + tf <= now_ms
    rep.unclosed_dropped = int((~closed).sum())
    r = r[closed]

    in_range = (r["open_time_ms"] >= _ms(start)) & (r["open_time_ms"] < _ms(end))
    rep.out_of_range_dropped = int((~in_range).sum())
    r = r[in_range]

    idx = pd.DatetimeIndex(pd.to_datetime(r["open_time_ms"], unit="ms", utc=True))
    df = r.drop(columns=["open_time_ms"]).astype(float)
    df.index = idx.rename("open_time")
    return df.sort_index(kind="stable"), rep


def validate(df: pd.DataFrame, rep: DataReport) -> tuple[pd.DataFrame, DataReport]:
    """Report duplicates, missing candles and off-grid timestamps.

    Duplicates are reported AND deduped (keeping the first row in time order,
    which is a real observation, not a filled value). Gaps are reported only
    and never filled.
    """
    dup_first = df.index.duplicated(keep="first")
    rep.duplicate_rows += int(dup_first.sum())
    rep.duplicate_times = df.index[df.index.duplicated(keep=False)].unique()
    df = df[~dup_first]

    rep.rows = len(df)
    if len(df):
        rep.first, rep.last = df.index[0], df.index[-1]
        freq = TF_FREQ[rep.timeframe]
        expected = pd.date_range(df.index[0], df.index[-1], freq=freq)
        rep.expected_rows = len(expected)
        rep.missing = expected.difference(df.index)
        rep.off_grid = int((df.index != df.index.floor(freq)).sum())
    return df, rep


def gap_runs(missing: pd.DatetimeIndex, timeframe: str) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Compress a missing-timestamp index into (first, last, count) runs."""
    if len(missing) == 0:
        return []
    step = pd.Timedelta(seconds=TF_SECONDS[timeframe])
    runs = []
    run_start = prev = missing[0]
    for t in missing[1:]:
        if t - prev == step:
            prev = t
        else:
            runs.append((run_start, prev, 0))
            run_start = prev = t
    runs.append((run_start, prev, 0))
    return [(a, b, int((b - a) / step) + 1) for a, b, _ in runs]


def cache_path(cache_dir, timeframe: str, symbol: str = SYMBOL) -> Path:
    return Path(cache_dir) / f"{symbol.replace('/', '').lower()}_{timeframe}.csv"


def save_cache(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="open_time")


def load_cache(path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True), name="open_time")
    return df.sort_index()


def get_candles(
    timeframe: str,
    cache_dir="data",
    refresh: bool = False,
    exchange=None,
    now: pd.Timestamp | None = None,
    symbol: str = SYMBOL,
) -> tuple[pd.DataFrame, DataReport]:
    """Load candles for timeframe, downloading and caching if needed.

    Returns (clean deduped df indexed by open_time UTC, DataReport).
    Gaps in the data are left as gaps.
    """
    if timeframe not in TF_MS:
        raise ValueError(f"unsupported timeframe {timeframe!r}")
    path = cache_path(cache_dir, timeframe, symbol)

    if path.exists() and not refresh:
        df = load_cache(path)
        rep = DataReport(symbol=symbol, timeframe=timeframe, source="cache")
    else:
        raw = fetch_ohlcv(symbol=symbol, timeframe=timeframe, exchange=exchange)
        df, rep = clean(raw, timeframe, now=now, symbol=symbol)
        rep.source = "fetch"
        save_cache(df, path)

    return validate(df, rep)


def slice_for_run(df: pd.DataFrame, holdout: bool = False) -> pd.DataFrame:
    """Candles a run is allowed to see.

    Dev runs never see a candle at or after HOLDOUT_START. Holdout runs see
    the full cached history (earlier candles only feed indicator warm-up;
    the engine refuses to trade before trade_start()).
    """
    end = DATA_END if holdout else HOLDOUT_START
    return df.loc[df.index < end].copy()


def trade_start(holdout: bool = False) -> pd.Timestamp:
    return HOLDOUT_START if holdout else DEV_START


def format_report(rep: DataReport) -> str:
    lines = [
        f"{rep.symbol} {rep.timeframe}  [{rep.source}]",
        f"  range: {rep.first}  ->  {rep.last}",
        f"  rows: {rep.rows}  (expected on grid: {rep.expected_rows})",
    ]
    runs = gap_runs(rep.missing, rep.timeframe)
    lines.append(
        f"  missing candles (reported, NOT filled): {rep.missing_count} in {len(runs)} gap(s)"
    )
    for a, b, n in runs[:10]:
        lines.append(f"    {a} .. {b}  ({n} candle{'s' if n > 1 else ''})")
    if len(runs) > 10:
        lines.append(f"    ... and {len(runs) - 10} more gaps")
    lines += [
        f"  duplicate rows dropped: {rep.duplicate_rows}",
        f"  off-grid timestamps: {rep.off_grid}",
        f"  unclosed candles dropped: {rep.unclosed_dropped}",
        f"  out-of-range rows dropped: {rep.out_of_range_dropped}",
    ]
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Download/cache BTC/USDT candles")
    p.add_argument("--refresh", action="store_true", help="re-download even if cached")
    p.add_argument("--cache-dir", default="data")
    args = p.parse_args(argv)
    for tf in ("15m", "1h"):
        _, rep = get_candles(tf, cache_dir=args.cache_dir, refresh=args.refresh)
        print(format_report(rep))
        print()


if __name__ == "__main__":
    main()
