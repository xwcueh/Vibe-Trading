"""Unit tests for ``backtest.benchmark`` — benchmark resolution and returns.

The module maps a strategy's symbols + data source onto a benchmark ticker and
turns the fetched close series into per-bar / total returns. Only the fetch step
touches the network, so it is stubbed here and everything around it (market
inference, explicit overrides, empty/short/degenerate series, fetch failures)
is exercised directly.
"""

from __future__ import annotations

import pandas as pd
import pytest

from backtest import benchmark
from backtest.benchmark import BenchmarkResult, resolve_benchmark


def _close_frame(values: list[float]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"close": values}, index=index)


class TestInferMarket:
    @pytest.mark.parametrize(
        ("codes", "source", "expected"),
        [
            ([], "yfinance", "us_equity"),
            (["AAPL"], "yfinance", "us_equity"),
            (["AAPL.US"], "yfinance", "us_equity"),
            (["0700.HK"], "yfinance", "hk_equity"),
            (["BTC-USDT"], "yfinance", "crypto"),
            (["BTC/USDT"], "yfinance", "crypto"),
            (["ANY"], "okx", "crypto"),
            (["ANY"], "ccxt", "crypto"),
            (["000300"], "tushare", "a_share"),
            (["600519"], "akshare", "a_share"),
            (["IF2403"], "tushare", "futures"),
            (["TF2403"], "tushare", "futures"),
            (["SOMETHING"], "tushare", "a_share"),
        ],
    )
    def test_inference(self, codes: list[str], source: str, expected: str) -> None:
        assert benchmark._infer_market(codes, source) == expected

    def test_codes_are_matched_case_insensitively(self) -> None:
        assert benchmark._infer_market(["0700.hk"], "yfinance") == "hk_equity"

    def test_only_the_first_code_drives_inference(self) -> None:
        assert benchmark._infer_market(["AAPL", "BTC-USDT"], "yfinance") == "us_equity"


class TestResolveTicker:
    def test_explicit_override_wins(self) -> None:
        assert benchmark._resolve_ticker(["000300"], "tushare", "QQQ") == "QQQ"

    @pytest.mark.parametrize(
        ("codes", "source", "expected"),
        [
            (["AAPL"], "yfinance", "SPY"),
            (["0700.HK"], "yfinance", "HK.03100"),
            (["000300"], "tushare", "000300.SH"),
            (["BTC-USDT"], "ccxt", "BTC-USDT"),
            (["IF2403"], "tushare", "ES.CME"),
        ],
    )
    def test_market_defaults(self, codes: list[str], source: str, expected: str) -> None:
        assert benchmark._resolve_ticker(codes, source, None) == expected

    def test_market_without_a_benchmark_resolves_to_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(benchmark, "_infer_market", lambda codes, source: "forex")
        assert benchmark._resolve_ticker(["EURUSD"], "yfinance", None) is None


class TestResolveBenchmark:
    def test_returns_series_and_total_return(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, str, str, str]] = []

        def fake_fetch(ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
            calls.append((ticker, start, end, interval))
            return _close_frame([100.0, 110.0, 121.0])

        monkeypatch.setattr(benchmark, "_fetch_benchmark", fake_fetch)
        result = resolve_benchmark(["AAPL"], "yfinance", "2024-01-01", "2024-01-03")

        assert isinstance(result, BenchmarkResult)
        assert calls == [("SPY", "2024-01-01", "2024-01-03", "1D")]
        assert result.ticker == "SPY"
        assert result.total_ret == pytest.approx(0.21)
        # The first bar has no prior close, so its return is zeroed rather than NaN.
        assert result.ret_series.iloc[0] == 0.0
        assert result.ret_series.iloc[1] == pytest.approx(0.10)

    def test_explicit_ticker_and_interval_are_forwarded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, str, str, str]] = []

        def fake_fetch(ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
            calls.append((ticker, start, end, interval))
            return _close_frame([1.0, 2.0])

        monkeypatch.setattr(benchmark, "_fetch_benchmark", fake_fetch)
        result = resolve_benchmark(
            ["EURUSD"], "yfinance", "2024-01-01", "2024-01-02",
            interval="1H", explicit="QQQ",
        )
        assert calls == [("QQQ", "2024-01-01", "2024-01-02", "1H")]
        assert result is not None and result.ticker == "QQQ"

    def test_no_benchmark_for_the_market_skips_the_fetch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unexpected(*_args: object, **_kwargs: object) -> pd.DataFrame:
            raise AssertionError("fetch must not run when no ticker resolves")

        monkeypatch.setattr(benchmark, "_infer_market", lambda codes, source: "forex")
        monkeypatch.setattr(benchmark, "_fetch_benchmark", unexpected)
        assert resolve_benchmark(["EURUSD"], "yfinance", "2024-01-01", "2024-01-05") is None

    def test_fetch_failure_degrades_to_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_args: object, **_kwargs: object) -> pd.DataFrame:
            raise ConnectionError("yfinance unreachable")

        monkeypatch.setattr(benchmark, "_fetch_benchmark", boom)
        assert resolve_benchmark(["AAPL"], "yfinance", "2024-01-01", "2024-01-05") is None

    @pytest.mark.parametrize(
        "frame",
        [
            pd.DataFrame(),
            pd.DataFrame({"open": [1.0, 2.0]}),
            _close_frame([100.0]),
            pd.DataFrame({"close": [None, None]}),
        ],
        ids=["empty", "no-close-column", "single-bar", "all-nan"],
    )
    def test_unusable_frames_degrade_to_none(
        self, monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame
    ) -> None:
        monkeypatch.setattr(benchmark, "_fetch_benchmark", lambda *a, **k: frame)
        assert resolve_benchmark(["AAPL"], "yfinance", "2024-01-01", "2024-01-05") is None


class TestFetchBenchmark:
    def test_dict_result_is_unwrapped_by_ticker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = _close_frame([1.0, 2.0])

        class _Loader:
            def fetch(self, codes: list[str], start: str, end: str, interval: str = "1D"):
                assert codes == ["SPY"]
                return {"SPY": frame}

        monkeypatch.setattr(benchmark, "YfinanceLoader", _Loader)
        assert benchmark._fetch_benchmark("SPY", "2024-01-01", "2024-01-02", "1D") is frame

    def test_dataframe_result_is_returned_as_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = _close_frame([1.0, 2.0])

        class _Loader:
            def fetch(self, *_args: object, **_kwargs: object) -> pd.DataFrame:
                return frame

        monkeypatch.setattr(benchmark, "YfinanceLoader", _Loader)
        assert benchmark._fetch_benchmark("SPY", "2024-01-01", "2024-01-02", "1D") is frame

    @pytest.mark.parametrize(
        "payload",
        [None, [], {"SPY": None}, {"OTHER": _close_frame([1.0, 2.0])}, {"SPY": pd.DataFrame()}],
        ids=["none", "list", "none-entry", "missing-ticker", "empty-frame"],
    )
    def test_unusable_loader_payloads_yield_an_empty_frame(
        self, monkeypatch: pytest.MonkeyPatch, payload: object
    ) -> None:
        class _Loader:
            def fetch(self, *_args: object, **_kwargs: object) -> object:
                return payload

        monkeypatch.setattr(benchmark, "YfinanceLoader", _Loader)
        result = benchmark._fetch_benchmark("SPY", "2024-01-01", "2024-01-02", "1D")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
