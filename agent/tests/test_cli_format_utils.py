"""Unit tests for ``cli.utils.format`` — the pure CLI formatting helpers.

The module is the shared source of truth for durations, token counts and
abbreviated numbers printed by the interactive CLI (spinner clock, run footer,
status bar), so every branch — including the ``None`` / negative / bad-input
tolerances promised in its docstring — is pinned here.
"""

from __future__ import annotations

import pytest

from cli.utils.format import abbreviate_num, format_duration, format_tokens


class TestFormatDuration:
    @pytest.mark.parametrize(
        ("ms", "expected"),
        [
            (0, "0ms"),
            (230, "230ms"),
            (999, "999ms"),
            (1_000, "1.0s"),
            (1_440, "1.4s"),
            (59_949, "59.9s"),
            (60_000, "1m 00s"),
            (125_000, "2m 05s"),
            (3_600_000, "1h 00m"),
            (3_900_000, "1h 05m"),
        ],
    )
    def test_milliseconds_scale(self, ms: int, expected: str) -> None:
        assert format_duration(ms) == expected

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0.23, "230ms"), (1.4, "1.4s"), (125, "2m 05s")],
    )
    def test_seconds_unit(self, seconds: float, expected: str) -> None:
        assert format_duration(seconds, unit="s") == expected

    @pytest.mark.parametrize("value", [None, -1, -0.5, "abc", object()])
    def test_missing_or_invalid_renders_dash(self, value: object) -> None:
        assert format_duration(value) == "—"  # type: ignore[arg-type]

    def test_numeric_string_is_accepted(self) -> None:
        # float() succeeds, so callers may hand over raw counter strings.
        assert format_duration("1500") == "1.5s"

    def test_unknown_unit_raises(self) -> None:
        with pytest.raises(ValueError, match="unit must be"):
            format_duration(1_000, unit="minutes")


class TestFormatTokens:
    @pytest.mark.parametrize(
        ("count", "expected"),
        [
            (452, "452 tokens"),
            (999, "999 tokens"),
            (1_000, "1.0k tokens"),
            (1_234, "1.2k tokens"),
            (999_999, "1000.0k tokens"),
            (1_000_000, "1.0M tokens"),
            (3_400_000, "3.4M tokens"),
            (1_000_000_000, "1.0B tokens"),
        ],
    )
    def test_magnitude_suffixes(self, count: int, expected: str) -> None:
        assert format_tokens(count) == expected

    @pytest.mark.parametrize("value", [None, 0, -5, "abc"])
    def test_missing_or_invalid_renders_zero(self, value: object) -> None:
        assert format_tokens(value) == "0 tokens"  # type: ignore[arg-type]

    def test_float_is_coerced_to_int(self) -> None:
        assert format_tokens(452.7) == "452 tokens"


class TestAbbreviateNum:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (452, "452"),
            (12_400, "12.4k"),
            (3_200_000, "3.2M"),
            (5_000_000_000, "5.0B"),
            (7_000_000_000_000, "7.0T"),
        ],
    )
    def test_plain_counts(self, value: float, expected: str) -> None:
        assert abbreviate_num(value) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0.003, "$0.003"),
            (0.0, "$0.000"),
            (1.42, "$1.42"),
            (1.0, "$1"),
            (2.50, "$2.5"),
            (12_400, "$12.4k"),
        ],
    )
    def test_currency_precision(self, value: float, expected: str) -> None:
        assert abbreviate_num(value, currency="$") == expected

    def test_non_integer_plain_value_keeps_decimals(self) -> None:
        assert abbreviate_num(1.5) == "1.5"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(-12_400, "-12.4k"), (-0.003, "-$0.003"), (-452, "-452")],
    )
    def test_sign_is_preserved_before_the_currency_symbol(
        self, value: float, expected: str
    ) -> None:
        currency = "$" if abs(value) < 1 else None
        assert abbreviate_num(value, currency=currency) == expected

    def test_beyond_trillions_falls_back_to_scientific(self) -> None:
        assert abbreviate_num(5e18) == "5.0e+18"

    @pytest.mark.parametrize("value", [None, "abc", object()])
    def test_missing_or_invalid_renders_dash(self, value: object) -> None:
        assert abbreviate_num(value) == "—"  # type: ignore[arg-type]
