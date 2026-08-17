"""Unit tests for ``src.channelsui.http_utils``.

These helpers sit in front of the WebSocket channel's HTTP surface: they
normalize route paths, split request paths into route + query, and coerce
whatever file-like object an HTTP adapter hands over into raw bytes. Path
normalization in particular is security-relevant (routes are matched against
the normalized value), so the collapsing/stripping rules are pinned exactly.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.channelsui import http_utils


class TestNormalizeConfigPath:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("/chat", "/chat"),
            ("chat", "/chat"),
            ("/chat/", "/chat"),
            ("/chat///ws//", "/chat/ws"),
            ("//chat", "/chat"),
            ("/", "/"),
            ("//", "/"),
            ("", "/"),
            ("   ", "/"),
            ("  /chat  ", "/chat"),
        ],
    )
    def test_normalization_rules(self, raw: str, expected: str) -> None:
        assert http_utils.normalize_config_path(raw) == expected

    def test_path_objects_are_accepted(self) -> None:
        assert http_utils.normalize_config_path(Path("/chat/ws/")) == "/chat/ws"

    def test_result_is_idempotent(self) -> None:
        once = http_utils.normalize_config_path("chat//ws/")
        assert http_utils.normalize_config_path(once) == once


class TestParseRequestPath:
    def test_route_and_query_are_split(self) -> None:
        route, query = http_utils.parse_request_path("/chat/?token=abc&mode=ws")
        assert route == "/chat"
        assert query == {"token": ["abc"], "mode": ["ws"]}

    def test_blank_query_values_are_kept(self) -> None:
        _, query = http_utils.parse_request_path("/chat?token=")
        assert query == {"token": [""]}

    def test_repeated_keys_collect_every_value(self) -> None:
        _, query = http_utils.parse_request_path("/chat?tag=a&tag=b")
        assert query == {"tag": ["a", "b"]}

    @pytest.mark.parametrize("path", ["", "/"])
    def test_empty_path_falls_back_to_root(self, path: str) -> None:
        assert http_utils.parse_request_path(path) == ("/", {})

    def test_fragment_is_discarded(self) -> None:
        route, query = http_utils.parse_request_path("/chat#anchor")
        assert route == "/chat"
        assert query == {}


class TestQueryFirst:
    def test_returns_the_first_value(self) -> None:
        assert http_utils.query_first({"tag": ["a", "b"]}, "tag") == "a"

    def test_missing_key_returns_none(self) -> None:
        assert http_utils.query_first({"tag": ["a"]}, "other") is None

    def test_empty_value_list_returns_none(self) -> None:
        assert http_utils.query_first({"tag": []}, "tag") is None


class TestParseAndValidateUrl:
    @pytest.mark.parametrize(
        ("url", "fragment"),
        [
            ("ftp://example.com/x", "Only http/https allowed"),
            ("not-a-url", "Only http/https allowed"),
            ("http://", "Missing domain"),
        ],
    )
    def test_offline_rejections(self, url: str, fragment: str) -> None:
        ok, error = http_utils.parse_and_validate_url(url)
        assert ok is False
        assert fragment in error

    def test_allow_loopback_is_forwarded_to_the_validator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[str, bool]] = []

        def fake_validate(url: str, *, allow_loopback: bool = False) -> tuple[bool, str]:
            seen.append((url, allow_loopback))
            return True, ""

        monkeypatch.setattr(http_utils, "validate_url_target", fake_validate)
        assert http_utils.parse_and_validate_url(
            "http://localhost:8000/x", allow_loopback=True
        ) == (True, "")
        assert seen == [("http://localhost:8000/x", True)]


class TestReadUploadedFile:
    def test_no_arguments_yields_empty_bytes(self) -> None:
        assert asyncio.run(http_utils.read_uploaded_file()) == b""

    @pytest.mark.parametrize(
        "payload", [b"hello", bytearray(b"hello")], ids=["bytes", "bytearray"]
    )
    def test_raw_buffers_pass_through(self, payload: object) -> None:
        assert asyncio.run(http_utils.read_uploaded_file(payload)) == b"hello"

    def test_sync_read_returning_bytes(self) -> None:
        class _Upload:
            def read(self) -> bytes:
                return b"hello"

        assert asyncio.run(http_utils.read_uploaded_file(_Upload())) == b"hello"

    def test_sync_read_returning_str_is_utf8_encoded(self) -> None:
        class _Upload:
            def read(self) -> str:
                return "héllo"

        assert asyncio.run(http_utils.read_uploaded_file(_Upload())) == "héllo".encode()

    def test_sync_read_returning_bytearray(self) -> None:
        class _Upload:
            def read(self) -> bytearray:
                return bytearray(b"hello")

        assert asyncio.run(http_utils.read_uploaded_file(_Upload())) == b"hello"

    def test_async_read_is_awaited(self) -> None:
        class _Upload:
            async def read(self) -> bytes:
                return b"hello"

        assert asyncio.run(http_utils.read_uploaded_file(_Upload())) == b"hello"

    def test_extra_kwargs_are_ignored(self) -> None:
        assert asyncio.run(http_utils.read_uploaded_file(b"hi", encoding="utf-8")) == b"hi"

    def test_object_without_read_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="does not provide read"):
            asyncio.run(http_utils.read_uploaded_file(object()))

    def test_read_returning_a_non_buffer_is_rejected(self) -> None:
        class _Upload:
            def read(self) -> int:
                return 42

        with pytest.raises(TypeError, match="did not return bytes"):
            asyncio.run(http_utils.read_uploaded_file(_Upload()))
