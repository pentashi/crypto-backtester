"""Tests for bt.data: cleaning, validation, caching, window slicing.

All network access is faked; these tests never hit Binance.
"""

import pandas as pd
import pytest

from bt import data as d

TF = "15m"
STEP_MS = d.TF_MS[TF]
LATE = pd.Timestamp("2027-01-01", tz="UTC")  # everything is closed by then


def ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def ts(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz="UTC")


def raw(times_ms, price=100.0) -> pd.DataFrame:
    n = len(times_ms)
    return pd.DataFrame(
        {
            "open_time_ms": list(times_ms),
            "open": [price] * n,
            "high": [price + 1] * n,
            "low": [price - 1] * n,
            "close": [price] * n,
            "volume": [1.0] * n,
        }
    )


def grid(start: str, n: int, step_ms: int = STEP_MS) -> list[int]:
    t0 = ms(start)
    return [t0 + i * step_ms for i in range(n)]


def clean_and_validate(times_ms, **kw):
    df, rep = d.clean(raw(times_ms), TF, now=kw.pop("now", LATE), **kw)
    return d.validate(df, rep)


# ---- clean() -------------------------------------------------------------


def test_clean_drops_unclosed_candles():
    times = grid("2025-01-01 00:00", 3)  # 00:00, 00:15, 00:30
    now = ts("2025-01-01 00:20")  # only the 00:00 candle has closed
    df, rep = d.clean(raw(times), TF, now=now)
    assert list(df.index) == [ts("2025-01-01 00:00")]
    assert rep.unclosed_dropped == 2


def test_clean_drops_out_of_range():
    times = [ms("2024-08-01"), ms("2025-01-01"), ms("2026-12-01")]  # last == DATA_END
    df, rep = d.clean(raw(times), TF, now=LATE)
    assert list(df.index) == [ts("2025-01-01")]
    assert rep.out_of_range_dropped == 2


def test_clean_empty_input():
    df, rep = d.clean(pd.DataFrame(columns=d.RAW_COLS), TF, now=LATE)
    assert len(df) == 0 and list(df.columns) == d.OHLCV
    assert str(df.index.tz) == "UTC"


def test_clean_sorts_and_produces_utc_index():
    times = grid("2025-01-01", 4)[::-1]  # reversed
    df, _ = d.clean(raw(times), TF, now=LATE)
    assert df.index.is_monotonic_increasing
    assert df.index[0] == ts("2025-01-01")


# ---- validate() ----------------------------------------------------------


def test_duplicates_reported_and_deduped_keep_first():
    times = grid("2025-01-01", 3)
    dup = raw(times + [times[1]], price=100.0)
    dup.loc[len(dup) - 1, "close"] = 999.0  # later copy has a different close
    df, rep = d.clean(dup, TF, now=LATE)
    df, rep = d.validate(df, rep)
    assert rep.duplicate_rows == 1
    assert list(rep.duplicate_times) == [ts("2025-01-01 00:15")]
    assert df.loc[ts("2025-01-01 00:15"), "close"] == 100.0  # first row kept
    assert rep.rows == 3


def test_gaps_reported_not_filled():
    times = grid("2025-01-01", 10)
    missing = [ts("2025-01-01 00:45"), ts("2025-01-01 01:00"), ts("2025-01-01 01:45")]
    keep = [t for t in times if t not in {int(m.timestamp() * 1000) for m in missing}]
    df, rep = clean_and_validate(keep)
    assert rep.missing_count == 3
    assert set(rep.missing) == set(missing)
    assert rep.expected_rows == 10 and rep.rows == 7
    # missing candles must remain absent from the data
    for m in missing:
        assert m not in df.index


def test_gap_runs_compression():
    missing = pd.DatetimeIndex(
        [ts("2025-01-01 00:45"), ts("2025-01-01 01:00"), ts("2025-01-01 01:45")]
    )
    runs = d.gap_runs(missing, TF)
    assert runs == [
        (ts("2025-01-01 00:45"), ts("2025-01-01 01:00"), 2),
        (ts("2025-01-01 01:45"), ts("2025-01-01 01:45"), 1),
    ]


def test_complete_grid_has_no_gaps():
    _, rep = clean_and_validate(grid("2025-01-01", 20))
    assert rep.missing_count == 0 and rep.off_grid == 0 and rep.rows == 20


def test_off_grid_timestamps_detected():
    times = grid("2025-01-01", 4) + [ms("2025-01-01 01:07")]  # 7min past the hour
    _, rep = clean_and_validate(times)
    assert rep.off_grid == 1


# ---- fetch pagination (fake exchange) -------------------------------------


class FakeExchange:
    """Mimics ccxt fetch_ohlcv: returns up to `limit` rows with ts >= since."""

    def __init__(self, open_times_ms, price=100.0):
        self.rows = [[t, price, price, price, price, 1.0] for t in open_times_ms]
        self.sinces: list[int] = []

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        self.sinces.append(since)
        return [r for r in self.rows if r[0] >= since][:limit]


def test_fetch_paginates_and_stops_at_end():
    times = grid("2025-01-01", 5)
    ex = FakeExchange(times)
    df = d.fetch_ohlcv(timeframe=TF, start=ts("2025-01-01"),
                       end=ts("2025-01-01 01:15"), exchange=ex, pause=0, limit=2)
    assert ex.sinces == [times[0], times[2], times[4]]
    assert list(df["open_time_ms"]) == times


def test_fetch_excludes_rows_at_or_after_end():
    times = grid("2025-01-01", 5)
    ex = FakeExchange(times)
    df = d.fetch_ohlcv(timeframe=TF, start=ts("2025-01-01"),
                       end=ts("2025-01-01 00:30"), exchange=ex, pause=0)
    assert list(df["open_time_ms"]) == times[:2]


def test_fetch_empty_when_no_data():
    ex = FakeExchange([])
    df = d.fetch_ohlcv(timeframe=TF, start=ts("2025-01-01"),
                       end=ts("2025-02-01"), exchange=ex, pause=0)
    assert df.empty and len(ex.sinces) == 1


# ---- cache + get_candles ---------------------------------------------------


def test_cache_roundtrip(tmp_path):
    df, _ = clean_and_validate(grid("2025-01-01", 10))
    p = d.cache_path(tmp_path, TF)
    d.save_cache(df, p)
    back = d.load_cache(p)
    pd.testing.assert_frame_equal(df, back)


def test_get_candles_fetches_then_uses_cache(tmp_path):
    times = grid("2025-01-01", 6)
    ex = FakeExchange(times)
    df1, rep1 = d.get_candles(TF, cache_dir=tmp_path, exchange=ex, now=LATE)
    assert rep1.source == "fetch" and rep1.rows == 6

    df2, rep2 = d.get_candles(TF, cache_dir=tmp_path)  # no exchange: must hit cache
    assert rep2.source == "cache"
    pd.testing.assert_frame_equal(df1, df2)


def test_get_candles_refresh_refetches(tmp_path):
    ex1 = FakeExchange(grid("2025-01-01", 6))
    d.get_candles(TF, cache_dir=tmp_path, exchange=ex1, now=LATE)
    ex2 = FakeExchange(grid("2025-01-01", 8))
    df, rep = d.get_candles(TF, cache_dir=tmp_path, refresh=True, exchange=ex2, now=LATE)
    assert rep.source == "fetch" and rep.rows == 8


# ---- window slicing (holdout lock) -----------------------------------------


def _spanning_boundary():
    times = grid("2026-05-31 20:00", 32)  # crosses 2026-06-01 00:00
    df, rep = clean_and_validate(times)
    return df


def test_dev_slice_never_sees_holdout_candles():
    df = _spanning_boundary()
    dev = d.slice_for_run(df, holdout=False)
    assert len(dev) > 0
    assert dev.index.max() < d.HOLDOUT_START


def test_holdout_slice_sees_holdout_but_not_past_data_end():
    df = _spanning_boundary()
    hold = d.slice_for_run(df, holdout=True)
    assert hold.index.max() >= d.HOLDOUT_START
    assert hold.index.max() < d.DATA_END


def test_trade_start_pins():
    assert d.trade_start(False) == d.DEV_START == ts("2024-12-01")
    assert d.trade_start(True) == d.HOLDOUT_START == ts("2026-06-01")
