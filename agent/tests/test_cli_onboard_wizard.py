"""Unit tests for ``cli.onboard`` — the first-launch setup wizard.

The wizard writes the user's only credential file, so the invariants pinned here
are the ones that matter if it misbehaves: ``.env`` is only written once every
step completes, cancelling leaves no config behind, back-stepping re-runs the
previous step, the partial file is 0600, and API keys are validated per provider.

All prompts are replaced with scripted stubs and ``HOME`` is redirected into a
tmp dir, so no test touches the real ``~/.vibe-trading``.
"""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any, Sequence

import pytest
from rich.console import Console

from cli import onboard
from cli.onboard import BACK, CANCEL, PROVIDERS, Provider


@pytest.fixture()
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect ``Path.home()`` into a temp dir."""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert onboard._env_dir() == tmp_path / ".vibe-trading"
    return tmp_path


@pytest.fixture()
def console() -> Console:
    import io

    return Console(file=io.StringIO(), width=100, no_color=True, highlight=False)


class TestRenderEnv:
    def test_key_order_is_preserved_and_blanks_are_dropped(self) -> None:
        body = onboard._render_env(
            {"LANGCHAIN_PROVIDER": "openai", "OPENAI_API_KEY": "", "MAX_RETRIES": "2"}
        )
        assert body == "LANGCHAIN_PROVIDER=openai\nMAX_RETRIES=2\n"

    def test_empty_mapping_still_ends_with_a_newline(self) -> None:
        assert onboard._render_env({}) == "\n"


class TestSavePartial:
    def test_partial_file_is_written_with_owner_only_permissions(
        self, home: Path
    ) -> None:
        onboard._save_partial({"OPENAI_API_KEY": "sk-abcdefghijkl"})
        partial = onboard._partial_path()
        assert partial.read_text(encoding="utf-8") == "OPENAI_API_KEY=sk-abcdefghijkl\n"
        assert stat.S_IMODE(partial.stat().st_mode) == 0o600
        assert not onboard._env_path().exists()

    def test_write_failures_are_swallowed(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_args: object, **_kwargs: object) -> None:
            raise OSError("read-only filesystem")

        monkeypatch.setattr(Path, "mkdir", boom)
        onboard._save_partial({"A": "1"})  # must not raise
        assert not onboard._partial_path().exists()


class TestFinalize:
    def test_env_is_written_atomically_and_partial_removed(self, home: Path) -> None:
        onboard._save_partial({"A": "1"})
        assert onboard._partial_path().exists()

        final = onboard._finalize({"LANGCHAIN_PROVIDER": "ollama", "MAX_RETRIES": "2"})

        assert final == onboard._env_path()
        assert final.read_text(encoding="utf-8") == (
            "LANGCHAIN_PROVIDER=ollama\nMAX_RETRIES=2\n"
        )
        assert stat.S_IMODE(final.stat().st_mode) == 0o600
        assert not onboard._partial_path().exists()
        # No temporary ".env.*" leftovers next to the final file.
        assert sorted(p.name for p in onboard._env_dir().iterdir()) == [".env"]

    def test_existing_env_is_replaced(self, home: Path) -> None:
        onboard._env_dir().mkdir(parents=True)
        onboard._env_path().write_text("STALE=1\n", encoding="utf-8")
        onboard._finalize({"FRESH": "1"})
        assert onboard._env_path().read_text(encoding="utf-8") == "FRESH=1\n"


class TestValidateKey:
    @pytest.fixture()
    def prefixed(self) -> Provider:
        return next(p for p in PROVIDERS if p.key == "openrouter")

    @pytest.fixture()
    def unprefixed(self) -> Provider:
        return next(p for p in PROVIDERS if p.key == "requesty")

    def test_empty_key_is_rejected(self, prefixed: Provider) -> None:
        assert onboard._validate_key(prefixed, "") == "API key cannot be empty."

    def test_wrong_prefix_is_rejected(self, prefixed: Provider) -> None:
        error = onboard._validate_key(prefixed, "sk-proj-abcdefghijkl")
        assert error == "Expected key to start with 'sk-or-'."

    def test_short_key_is_rejected(self, unprefixed: Provider) -> None:
        assert onboard._validate_key(unprefixed, "short") == "That key looks too short."

    def test_plausible_keys_pass(
        self, prefixed: Provider, unprefixed: Provider
    ) -> None:
        assert onboard._validate_key(prefixed, "sk-or-v1-abcdefghijkl") is None
        assert onboard._validate_key(unprefixed, "abcdefghijklmnop") is None


class TestSelectNumeric:
    CHOICES = (("a", "Alpha"), ("b", "Beta"))

    def _run(
        self, monkeypatch: pytest.MonkeyPatch, console: Console, *answers: str
    ) -> object:
        queue = list(answers)
        monkeypatch.setattr("builtins.input", lambda _prompt="": queue.pop(0))
        result = onboard._select_numeric(list(self.CHOICES), 0, console)
        assert queue == [], "not every scripted answer was consumed"
        return result

    def test_number_selects_the_matching_choice(
        self, monkeypatch: pytest.MonkeyPatch, console: Console
    ) -> None:
        assert self._run(monkeypatch, console, "2") == "b"

    def test_blank_input_takes_the_default(
        self, monkeypatch: pytest.MonkeyPatch, console: Console
    ) -> None:
        assert self._run(monkeypatch, console, "") == "a"

    @pytest.mark.parametrize("answer", ["b", "back", "BACK"])
    def test_back_words(
        self, monkeypatch: pytest.MonkeyPatch, console: Console, answer: str
    ) -> None:
        # "b" is a back word even though a choice value happens to be "b".
        assert self._run(monkeypatch, console, answer) is BACK

    @pytest.mark.parametrize("answer", ["q", "quit", "cancel"])
    def test_cancel_words(
        self, monkeypatch: pytest.MonkeyPatch, console: Console, answer: str
    ) -> None:
        assert self._run(monkeypatch, console, answer) is CANCEL

    @pytest.mark.parametrize("answer", ["9", "zzz"])
    def test_invalid_input_reprompts(
        self, monkeypatch: pytest.MonkeyPatch, console: Console, answer: str
    ) -> None:
        assert self._run(monkeypatch, console, answer, "2") == "b"
        assert "invalid selection" in console.file.getvalue()  # type: ignore[union-attr]

    def test_eof_cancels(
        self, monkeypatch: pytest.MonkeyPatch, console: Console
    ) -> None:
        def eof(_prompt: str = "") -> str:
            raise EOFError

        monkeypatch.setattr("builtins.input", eof)
        assert onboard._select_numeric(list(self.CHOICES), 0, console) is CANCEL


class _Script:
    """Scripted replacement for the wizard's selector / prompt helpers."""

    def __init__(self, selections: Sequence[object], texts: Sequence[object] = ()) -> None:
        self.selections = list(selections)
        self.texts = list(texts)
        self.prompts: list[str] = []

    def select(self, prompt: str, choices: Sequence[tuple[str, str]], **_kw: Any) -> object:
        self.prompts.append(prompt)
        return self.selections.pop(0)

    def text(self, prompt: str, **_kw: Any) -> object:
        self.prompts.append(prompt)
        return self.texts.pop(0)


def _install_script(
    monkeypatch: pytest.MonkeyPatch,
    selections: Sequence[object],
    texts: Sequence[object] = (),
) -> _Script:
    script = _Script(selections, texts)
    monkeypatch.setattr(onboard, "_select_with_back", script.select)
    monkeypatch.setattr(onboard, "_prompt_secret", script.text)
    monkeypatch.setattr(onboard, "_prompt_text", script.text)
    return script


def _env_values(path: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    )


class TestRunOnboarding:
    def test_happy_path_writes_every_answer(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["openai", "gpt-5.5", "600", "__skip__", "__skip__"],
            texts=["sk-abcdefghijkl"],
        )
        path = onboard.run_onboarding(console=console)

        assert path == onboard._env_path()
        values = _env_values(path)
        assert values["LANGCHAIN_PROVIDER"] == "openai"
        assert values["LANGCHAIN_MODEL_NAME"] == "gpt-5.5"
        assert values["OPENAI_API_KEY"] == "sk-abcdefghijkl"
        assert values["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
        assert values["TIMEOUT_SECONDS"] == "600"
        assert values["LANGCHAIN_TEMPERATURE"] == "0.0"
        assert "TUSHARE_TOKEN" not in values
        assert not onboard._partial_path().exists()

    def test_keyless_providers_skip_the_key_step(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script = _install_script(
            monkeypatch,
            selections=["ollama", "qwen2.5:32b", "2400", "__skip__", "__skip__"],
        )
        path = onboard.run_onboarding(console=console)

        assert path is not None
        values = _env_values(path)
        assert values["OLLAMA_BASE_URL"] == "http://localhost:11434"
        assert not any(k.endswith("_API_KEY") for k in values)
        assert script.texts == []  # no secret prompt was consumed
        assert "no API key needed" in console.file.getvalue()  # type: ignore[union-attr]

    def test_custom_model_id_is_prompted_for(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["ollama", "__custom__", "2400", "__skip__", "__skip__"],
            texts=["mistral:7b"],
        )
        path = onboard.run_onboarding(console=console)
        assert path is not None
        assert _env_values(path)["LANGCHAIN_MODEL_NAME"] == "mistral:7b"

    def test_blank_custom_model_falls_back_to_the_provider_default(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["ollama", "__custom__", "2400", "__skip__", "__skip__"],
            texts=[""],
        )
        path = onboard.run_onboarding(console=console)
        assert path is not None
        assert _env_values(path)["LANGCHAIN_MODEL_NAME"] == "qwen2.5:32b"

    def test_tushare_token_is_stored_when_supplied(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["ollama", "qwen2.5:32b", "2400", "__paste__", "__skip__"],
            texts=["  tushare-token  "],
        )
        path = onboard.run_onboarding(console=console)
        assert path is not None
        assert _env_values(path)["TUSHARE_TOKEN"] == "tushare-token"

    def test_blank_tushare_token_is_not_stored(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["ollama", "qwen2.5:32b", "2400", "__paste__", "__skip__"],
            texts=["   "],
        )
        path = onboard.run_onboarding(console=console)
        assert path is not None
        assert "TUSHARE_TOKEN" not in _env_values(path)

    def test_invalid_key_is_reprompted_until_valid(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["openai", "gpt-5.5", "2400", "__skip__", "__skip__"],
            texts=["too-short", "sk-abcdefghijkl"],
        )
        path = onboard.run_onboarding(console=console)
        assert path is not None
        assert _env_values(path)["OPENAI_API_KEY"] == "sk-abcdefghijkl"
        assert "Try again" in console.file.getvalue()  # type: ignore[union-attr]

    def test_back_from_step_two_reruns_the_provider_step(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script = _install_script(
            monkeypatch,
            selections=[
                "openai", BACK,  # pick OpenAI, then step back
                "ollama", "qwen2.5:32b", "2400", "__skip__", "__skip__",
            ],
        )
        path = onboard.run_onboarding(console=console)

        assert path is not None
        values = _env_values(path)
        assert values["LANGCHAIN_PROVIDER"] == "ollama"
        assert script.prompts[:3] == [
            "Pick a model provider",
            "Pick a model",
            "Pick a model provider",
        ]

    @pytest.mark.parametrize("sentinel", [BACK, CANCEL], ids=["back", "cancel"])
    def test_leaving_the_first_step_writes_nothing(
        self,
        home: Path,
        console: Console,
        monkeypatch: pytest.MonkeyPatch,
        sentinel: object,
    ) -> None:
        _install_script(monkeypatch, selections=[sentinel])
        assert onboard.run_onboarding(console=console) is None
        assert not onboard._env_path().exists()
        assert "Setup cancelled" in console.file.getvalue()  # type: ignore[union-attr]

    def test_cancel_midway_keeps_only_the_partial_file(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(monkeypatch, selections=["ollama", "qwen2.5:32b", CANCEL])
        assert onboard.run_onboarding(console=console) is None
        assert not onboard._env_path().exists()
        partial = _env_values(onboard._partial_path())
        assert partial["LANGCHAIN_PROVIDER"] == "ollama"

    def test_cancelling_the_secret_prompt_aborts_the_wizard(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["openai", "gpt-5.5"],
            texts=[CANCEL],
        )
        assert onboard.run_onboarding(console=console) is None
        assert not onboard._env_path().exists()

    def test_tour_choice_prints_the_starter_tip(
        self, home: Path, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_script(
            monkeypatch,
            selections=["ollama", "qwen2.5:32b", "2400", "__skip__", "__tour__"],
        )
        assert onboard.run_onboarding(console=console) is not None
        assert "analyze AAPL last 30 days" in console.file.getvalue()  # type: ignore[union-attr]

    def test_provider_catalogue_is_internally_consistent(self) -> None:
        keys = [p.key for p in PROVIDERS]
        assert len(keys) == len(set(keys))
        for provider in PROVIDERS:
            assert provider.default_model in provider.suggested_models
            assert provider.base_url.startswith("http")
            if provider.key_prefix:
                assert provider.key_env is not None


def test_step_callables_are_not_exported() -> None:
    # ``run_onboarding`` is the only supported entry point.
    assert onboard.__all__ == ["run_onboarding", "PROVIDERS", "Provider", "BACK", "CANCEL"]


def test_intro_header_mentions_the_config_path(console: Console) -> None:
    onboard._intro_header(console)
    assert "~/.vibe-trading/.env" in console.file.getvalue()  # type: ignore[union-attr]
