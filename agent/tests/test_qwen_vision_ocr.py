"""Unit tests for ``src.tools.ocr.qwen_vision_ocr``.

The cloud OCR engine uploads page images to DashScope, so its guard rails are
worth pinning: it must report itself unavailable without an API key (or without
the ``openai`` package), refuse to run in that state, send the configured model
with a PNG data URL, and degrade to an empty string rather than raising when the
remote call fails. The DashScope client is faked throughout — no request leaves
the test process.
"""

from __future__ import annotations

import base64
import io
import sys
import types
from typing import Any

import numpy as np
import pytest

from src.config.accessor import reset_env_config
from src.tools.ocr.qwen_vision_ocr import QwenVisionOcrEngine


class _FakeCompletions:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = types.SimpleNamespace(completions=completions)


def _response(content: str | None) -> Any:
    message = types.SimpleNamespace(content=content)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _install_fake_openai(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the ``openai`` module with a constructor recorder."""
    constructed: list[dict[str, Any]] = []

    class _OpenAI:
        def __init__(self, **kwargs: Any) -> None:
            constructed.append(kwargs)

    module = types.ModuleType("openai")
    module.OpenAI = _OpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", module)
    return constructed


@pytest.fixture()
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test-not-real")
    reset_env_config()


class TestIsAvailable:
    def test_unavailable_without_an_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        reset_env_config()
        engine = QwenVisionOcrEngine()
        assert engine.is_available() is False
        assert engine._client is None

    def test_unavailable_when_the_openai_package_is_missing(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        # A ``None`` entry makes ``from openai import OpenAI`` raise ImportError.
        monkeypatch.setitem(sys.modules, "openai", None)
        engine = QwenVisionOcrEngine()
        assert engine.is_available() is False
        assert engine._client is None

    def test_client_is_built_once_against_the_dashscope_endpoint(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        constructed = _install_fake_openai(monkeypatch)
        engine = QwenVisionOcrEngine()
        assert engine.is_available() is True
        assert engine.is_available() is True
        assert len(constructed) == 1
        assert constructed[0]["api_key"] == "sk-test-not-real"
        assert constructed[0]["base_url"].startswith("https://dashscope.aliyuncs.com")


class TestRecognize:
    def test_missing_api_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        reset_env_config()
        with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
            QwenVisionOcrEngine().recognize(np.zeros((2, 2, 3), dtype=np.uint8))

    def test_extracted_text_is_stripped(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        completions = _FakeCompletions(response=_response("  line one\nline two  "))
        engine = QwenVisionOcrEngine()
        monkeypatch.setattr(engine, "is_available", lambda: True)
        engine._client = _FakeClient(completions)

        assert engine.recognize(np.zeros((2, 2, 3), dtype=np.uint8)) == "line one\nline two"

    def test_request_carries_the_default_model_and_png_data_url(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        monkeypatch.delenv("VIBE_TRADING_OCR_QWEN_MODEL", raising=False)
        reset_env_config()
        completions = _FakeCompletions(response=_response("text"))
        engine = QwenVisionOcrEngine()
        monkeypatch.setattr(engine, "is_available", lambda: True)
        engine._client = _FakeClient(completions)

        engine.recognize(np.zeros((2, 2, 3), dtype=np.uint8))

        request = completions.calls[0]
        assert request["model"] == "qwen-vl-plus"
        assert request["temperature"] == 0.0
        system, user = request["messages"]
        assert system["role"] == "system"
        assert "OCR engine" in system["content"][0]["text"]
        image_url = user["content"][0]["image_url"]["url"]
        assert image_url.startswith("data:image/png;base64,")

    def test_configured_model_overrides_the_default(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        monkeypatch.setenv("VIBE_TRADING_OCR_QWEN_MODEL", "qwen-vl-max")
        reset_env_config()
        completions = _FakeCompletions(response=_response("text"))
        engine = QwenVisionOcrEngine()
        monkeypatch.setattr(engine, "is_available", lambda: True)
        engine._client = _FakeClient(completions)

        engine.recognize(np.zeros((2, 2, 3), dtype=np.uint8))
        assert completions.calls[0]["model"] == "qwen-vl-max"

    def test_null_content_becomes_an_empty_string(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        engine = QwenVisionOcrEngine()
        monkeypatch.setattr(engine, "is_available", lambda: True)
        engine._client = _FakeClient(_FakeCompletions(response=_response(None)))
        assert engine.recognize(np.zeros((2, 2, 3), dtype=np.uint8)) == ""

    def test_remote_failure_degrades_to_an_empty_string(
        self, monkeypatch: pytest.MonkeyPatch, api_key: None
    ) -> None:
        engine = QwenVisionOcrEngine()
        monkeypatch.setattr(engine, "is_available", lambda: True)
        engine._client = _FakeClient(
            _FakeCompletions(error=ConnectionError("dashscope unreachable"))
        )
        assert engine.recognize(np.zeros((2, 2, 3), dtype=np.uint8)) == ""


class TestNumpyToBase64:
    def test_encodes_a_decodable_png(self) -> None:
        from PIL import Image

        image = np.zeros((3, 4, 3), dtype=np.uint8)
        image[0, 0] = (255, 0, 0)

        encoded = QwenVisionOcrEngine._numpy_to_base64(image)
        decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))

        assert decoded.format == "PNG"
        assert decoded.size == (4, 3)
        assert np.array_equal(np.asarray(decoded), image)


def test_engine_name_is_stable() -> None:
    # ``VIBE_TRADING_OCR_ENGINE=qwen-vl`` selects the engine by this name.
    assert QwenVisionOcrEngine.name == "qwen-vl"
