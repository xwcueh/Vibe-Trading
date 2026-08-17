"""Unit tests for the ``cli.commands.show`` / ``cli.commands.session`` shims.

Both modules are thin slash-command routers that lazily import the heavy
``cli._legacy`` module (and the session search index) inside each handler, so
the contract worth pinning is: correct usage errors, correct exit codes, lazy
import target actually invoked, and no exception ever escaping to the REPL.
The legacy module is stubbed via ``sys.modules`` so the tests stay fast and
never touch the user's ``~/.vibe-trading`` state.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from cli.commands import session as session_cmd
from cli.commands import show as show_cmd


class _ConsoleCapture:
    """Records the renderables a command module prints."""

    def __init__(self) -> None:
        self.items: list[Any] = []

    def print(self, renderable: Any) -> None:
        self.items.append(renderable)

    @property
    def lines(self) -> list[str]:
        """Plain text of each printed renderable."""
        return [getattr(item, "plain", str(item)) for item in self.items]


@pytest.fixture()
def cap(monkeypatch: pytest.MonkeyPatch) -> _ConsoleCapture:
    """Replace the shared console in both command modules with a recorder."""
    capture = _ConsoleCapture()
    monkeypatch.setattr(show_cmd, "_resolve_console", lambda: capture)
    monkeypatch.setattr(session_cmd, "_resolve_console", lambda: capture)
    return capture


def _install_legacy(monkeypatch: pytest.MonkeyPatch, **attrs: Any) -> types.ModuleType:
    """Register a stub ``cli._legacy`` so the lazy imports resolve to it."""
    module = types.ModuleType("cli._legacy")
    for name, value in attrs.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "cli._legacy", module)
    return module


class TestShowCommands:
    def test_show_requires_a_run_id(self, cap: _ConsoleCapture) -> None:
        assert show_cmd.cmd_show(None) == 1
        assert cap.lines == ["Usage: /show <run_id>"]

    def test_show_forwards_the_run_id_to_the_legacy_handler(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        seen: list[str] = []
        _install_legacy(monkeypatch, cmd_show=seen.append)
        assert show_cmd.cmd_show(None, "run-1", "ignored") == 0
        assert seen == ["run-1"]
        assert cap.lines == []

    def test_show_reports_legacy_failures_without_raising(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        def boom(_run_id: str) -> None:
            raise RuntimeError("run not found")

        _install_legacy(monkeypatch, cmd_show=boom)
        assert show_cmd.cmd_show(None, "run-1") == 1
        assert cap.lines == ["/show failed: run not found"]

    def test_skill_takes_no_arguments(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        calls: list[int] = []
        _install_legacy(monkeypatch, cmd_skills=lambda: calls.append(1))
        assert show_cmd.cmd_skill(None) == 0
        assert calls == [1]
        assert cap.lines == []

    def test_skill_reports_legacy_failures(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        def boom() -> None:
            raise OSError("skills dir missing")

        _install_legacy(monkeypatch, cmd_skills=boom)
        assert show_cmd.cmd_skill(None) == 1
        assert cap.lines == ["/skill failed: skills dir missing"]

    def test_pine_requires_a_run_id(self, cap: _ConsoleCapture) -> None:
        assert show_cmd.cmd_pine(None) == 1
        assert cap.lines == ["Usage: /pine <run_id>"]

    def test_pine_forwards_the_run_id(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        seen: list[str] = []
        _install_legacy(monkeypatch, cmd_pine=seen.append)
        assert show_cmd.cmd_pine(None, "run-9") == 0
        assert seen == ["run-9"]

    def test_pine_reports_legacy_failures(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        def boom(_run_id: str) -> None:
            raise ValueError("no backtest for run")

        _install_legacy(monkeypatch, cmd_pine=boom)
        assert show_cmd.cmd_pine(None, "run-9") == 1
        assert cap.lines == ["/pine failed: no backtest for run"]

    @pytest.mark.parametrize("command", ["show", "skill", "pine"])
    def test_run_dispatches_to_each_registered_handler(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture, command: str
    ) -> None:
        seen: list[tuple[str, tuple[str, ...]]] = []

        def handler(_ctx: Any, *args: str) -> int:
            seen.append((command, args))
            return 0

        monkeypatch.setitem(show_cmd._DISPATCH, command, handler)
        assert show_cmd.run(None, command, "run-1") == 0
        assert seen == [(command, ("run-1",))]

    def test_run_defaults_to_show(self, cap: _ConsoleCapture) -> None:
        # Default command with no args hits /show's usage guard.
        assert show_cmd.run(None) == 1
        assert cap.lines == ["Usage: /show <run_id>"]

    def test_run_rejects_unknown_commands(self, cap: _ConsoleCapture) -> None:
        assert show_cmd.run(None, "nope") == 1
        assert cap.lines == ["Unknown show command: /nope"]


class TestSessionCommands:
    def test_history_delegates_to_legacy_cmd_sessions(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        calls: list[int] = []
        _install_legacy(monkeypatch, cmd_sessions=lambda: calls.append(1))
        assert session_cmd.cmd_history(None) == 0
        assert calls == [1]
        assert cap.lines == []

    def test_history_reports_legacy_failures(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        def boom() -> None:
            raise RuntimeError("store unreadable")

        _install_legacy(monkeypatch, cmd_sessions=boom)
        assert session_cmd.cmd_history(None) == 1
        assert cap.lines == ["/history failed: store unreadable"]

    def test_search_requires_a_query(self, cap: _ConsoleCapture) -> None:
        assert session_cmd.cmd_search(None) == 1
        assert cap.lines == ["Usage: /search <query>"]

    def test_search_joins_argv_into_one_query_and_prints_hits(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        queries: list[str] = []

        class _Hit:
            def __init__(self, session_id: str, title: str, snippet: str | None) -> None:
                self.session_id = session_id
                self.title = title
                self.snippet = snippet

        class _Index:
            def search(self, query: str) -> list[_Hit]:
                queries.append(query)
                return [
                    _Hit("s-1", "Momentum research", ">>>momentum<<<"),
                    _Hit("s-2", "Untitled", None),
                ]

        monkeypatch.setattr(
            "src.session.search.get_shared_index", lambda: _Index(), raising=True
        )
        assert session_cmd.cmd_search(None, "momentum", "backtest") == 0
        assert queries == ["momentum backtest"]
        assert cap.lines == [
            "s-1  Momentum research  >>>momentum<<<",
            "s-2  Untitled  ",
        ]

    def test_search_reports_an_empty_result_set(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        class _Index:
            def search(self, query: str) -> list[object]:
                return []

        monkeypatch.setattr(
            "src.session.search.get_shared_index", lambda: _Index(), raising=True
        )
        assert session_cmd.cmd_search(None, "ghost") == 0
        assert cap.lines == ["No matches for 'ghost'."]

    def test_search_reports_index_failures_without_raising(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        def boom() -> object:
            raise RuntimeError("fts5 unavailable")

        monkeypatch.setattr("src.session.search.get_shared_index", boom, raising=True)
        assert session_cmd.cmd_search(None, "momentum") == 1
        assert cap.lines == ["/search failed: fts5 unavailable"]

    def test_export_prints_the_placeholder_panel(self, cap: _ConsoleCapture) -> None:
        assert session_cmd.cmd_export(None) == 0
        assert len(cap.items) == 1
        assert cap.items[0].title == "/export"
        assert "not yet wired up" in cap.items[0].renderable.plain

    def test_run_defaults_to_history(
        self, monkeypatch: pytest.MonkeyPatch, cap: _ConsoleCapture
    ) -> None:
        calls: list[int] = []
        _install_legacy(monkeypatch, cmd_sessions=lambda: calls.append(1))
        assert session_cmd.run(None) == 0
        assert calls == [1]

    def test_run_dispatches_export(self, cap: _ConsoleCapture) -> None:
        assert session_cmd.run(None, "export") == 0
        assert len(cap.items) == 1

    def test_run_rejects_unknown_commands(self, cap: _ConsoleCapture) -> None:
        assert session_cmd.run(None, "nope") == 1
        assert cap.lines == ["Unknown session command: /nope"]
