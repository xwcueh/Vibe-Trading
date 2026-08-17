"""Unit tests for the shared broker-payload extraction helpers.

Every connector reads SDK payloads through these three primitives, so their
tolerance is pinned here: they must accept mappings, attribute objects,
bare objects where a list is documented, and ``None`` — always returning the
caller's default instead of raising.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.trading.connectors._extraction import as_iter, first, obj_get


def test_as_iter_tolerates_none_single_and_sequences() -> None:
    assert as_iter(None) == []
    assert as_iter("AAPL") == ["AAPL"]
    assert as_iter(["a", "b"]) == ["a", "b"]
    assert as_iter(("a", "b")) == ["a", "b"]

    obj = SimpleNamespace(symbol="AAPL")
    assert as_iter(obj) == [obj]


def test_as_iter_copies_input_sequence() -> None:
    source = ["a"]
    out = as_iter(source)
    out.append("b")
    assert source == ["a"]


def test_obj_get_reads_mappings_and_attributes() -> None:
    assert obj_get({"qty": 3}, "qty") == 3
    assert obj_get(SimpleNamespace(qty=3), "qty") == 3


def test_obj_get_returns_default_for_missing_and_none() -> None:
    assert obj_get({"qty": 3}, "price") is None
    assert obj_get(SimpleNamespace(qty=3), "price", 0) == 0
    assert obj_get(None, "qty", 0) == 0


def test_first_picks_earliest_non_none_alias() -> None:
    payload = {"qty": None, "quantity": 5, "size": 9}
    assert first(payload, ("qty", "quantity", "size")) == 5
    assert first(SimpleNamespace(size=9), ("qty", "quantity", "size")) == 9


def test_first_falls_back_to_default() -> None:
    assert first({"qty": None}, ("qty", "quantity"), 0) == 0
    assert first(None, ("qty",), 0) == 0
