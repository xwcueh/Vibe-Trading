"""Unit tests for the shared loader frame/batch helpers.

The provider loaders now delegate their frame shaping and per-symbol cache
loop to :mod:`backtest.loaders.base`, so the contract every one of them
inherits is pinned here:

- ``normalize_ohlcv_frame`` renames, indexes, sorts, coerces and drops bars
  with an unusable price, from either a date column or the existing index.
- Epoch timestamps land on a ``datetime64[ns]`` index like every other loader.
- ``clip_to_window`` keeps the whole of ``end_date``, intraday bars included.
- ``fetch_symbols_cached`` skips empty results and never lets one failing
  symbol abort the batch.
"""

from __future__ import annotations

import pandas as pd
import pytest

from backtest.loaders.base import (
    OHLCV_COLUMNS,
    clip_to_window,
    fetch_symbols_cached,
    normalize_ohlcv_frame,
)


def _frame(**columns: list) -> pd.DataFrame:
    return pd.DataFrame(columns)


def test_normalize_renames_indexes_and_sorts() -> None:
    raw = _frame(
        Date=["2024-01-03", "2024-01-02"],
        Open=[2.0, 1.0],
        High=[2.5, 1.5],
        Low=[1.8, 0.9],
        Close=[2.2, 1.2],
        Volume=[20, 10],
        Extra=["x", "y"],
    )

    out = normalize_ohlcv_frame(
        raw,
        rename={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "Missing": "nope",
        },
        date_col="Date",
    )

    assert list(out.columns) == list(OHLCV_COLUMNS)
    assert out.index.name == "trade_date"
    assert list(out.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert out["close"].tolist() == [1.2, 2.2]


def test_normalize_drops_unparseable_rows() -> None:
    raw = _frame(
        date=["2024-01-02", "not-a-date", "2024-01-04"],
        open=[1.0, 2.0, 3.0],
        high=[1.0, 2.0, 3.0],
        low=[1.0, 2.0, 3.0],
        close=[1.0, 2.0, "bad"],
        volume=[1, 2, 3],
    )

    out = normalize_ohlcv_frame(raw, date_col="date")

    # Bad timestamp and unparseable close are both dropped, not raised.
    assert list(out.index) == [pd.Timestamp("2024-01-02")]


def test_normalize_fills_missing_volume() -> None:
    raw = _frame(
        date=["2024-01-02"], open=[1.0], high=[2.0], low=[0.5], close=[1.5],
    )

    out = normalize_ohlcv_frame(raw, date_col="date", fill_volume=True)

    assert out["volume"].tolist() == [0.0]


def test_normalize_epoch_seconds_index_is_nanosecond() -> None:
    raw = _frame(
        trade_date=[1704153600],
        open=[1.0], high=[2.0], low=[0.5], close=[1.5], volume=[7],
    )

    out = normalize_ohlcv_frame(
        raw, date_col="trade_date", date_unit="s", as_float=True,
    )

    assert out.index.dtype == "datetime64[ns]"
    assert (out.dtypes == "float64").all()


def test_normalize_uses_existing_index_when_no_date_col() -> None:
    raw = _frame(open=[1.0], high=[2.0], low=[0.5], close=[1.5], volume=[3])
    raw.index = ["2024-01-02"]

    out = normalize_ohlcv_frame(raw)

    assert list(out.index) == [pd.Timestamp("2024-01-02")]


def test_normalize_rejects_unknown_date_column() -> None:
    with pytest.raises(KeyError):
        normalize_ohlcv_frame(_frame(open=[1.0]), date_col="nope")


def test_clip_to_window_keeps_whole_end_date() -> None:
    index = pd.to_datetime(
        ["2024-01-01 00:00", "2024-01-02 09:30", "2024-01-02 15:00", "2024-01-03 09:30"]
    )
    frame = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)

    out = clip_to_window(frame, "2024-01-02", "2024-01-02")

    assert out["close"].tolist() == [2.0, 3.0]


def _one_bar(day: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
        index=pd.DatetimeIndex([pd.Timestamp(day)], name="trade_date"),
    )


def test_fetch_symbols_cached_skips_empty_and_missing() -> None:
    def fetch_one(code: str) -> pd.DataFrame | None:
        if code == "EMPTY":
            return pd.DataFrame()
        if code == "NONE":
            return None
        return _one_bar("2024-01-02")

    out = fetch_symbols_cached(
        source="unit-test",
        codes=["OK", "EMPTY", "NONE"],
        start_date="2024-01-02",
        end_date="2024-01-02",
        interval="1D",
        fetch_one=fetch_one,
    )

    assert list(out) == ["OK"]


def test_fetch_symbols_cached_isolates_symbol_failures() -> None:
    seen: list[str] = []

    def fetch_one(code: str) -> pd.DataFrame:
        seen.append(code)
        if code == "BOOM":
            raise RuntimeError("provider exploded")
        return _one_bar("2024-01-02")

    out = fetch_symbols_cached(
        source="unit-test",
        codes=["BOOM", "GOOD"],
        start_date="2024-01-02",
        end_date="2024-01-02",
        interval="1D",
        fetch_one=fetch_one,
    )

    assert seen == ["BOOM", "GOOD"]
    assert list(out) == ["GOOD"]
