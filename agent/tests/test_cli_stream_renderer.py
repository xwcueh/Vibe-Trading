"""Unit tests for ``cli.stream`` — spinner + streaming tool/answer renderer.

``cli/stream.py`` drives everything the user sees during an interactive turn:
the transient thinking spinner, the ``⏺ Tool Name (args)  duration · summary``
lines, the final answer block and the run footer. The module had no direct
coverage, so these tests pin the pure helpers (name beautification, argument
previews) and exercise the renderer against an in-memory ``rich`` console.
"""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from cli import stream
from cli.stream import (
    StreamRenderer,
    ThinkingSpinner,
    ToolCall,
    beautify_tool_name,
    summarize_args,
)


@pytest.fixture()
def console() -> Console:
    """A non-terminal console writing into a buffer we can assert on."""
    return Console(file=io.StringIO(), width=120, no_color=True, highlight=False)


def output(console: Console) -> str:
    return console.file.getvalue()  # type: ignore[union-attr]


class TestBeautifyToolName:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("get_market_data", "Market Data"),
            ("run_backtest", "Backtest"),
            ("fetch_news", "News"),
            ("calculate_dcf", "DCF"),
            ("calc_roe", "ROE"),
            ("compute_pe_ratio", "PE Ratio"),
            ("web_search", "Web Search"),
            ("load_csv_file", "CSV File"),
            ("do_thing", "Thing"),
            ("build_report", "Report"),
        ],
    )
    def test_prefixes_stripped_and_acronyms_uppercased(
        self, raw: str, expected: str
    ) -> None:
        assert beautify_tool_name(raw) == expected

    def test_empty_input_returned_verbatim(self) -> None:
        assert beautify_tool_name("") == ""

    def test_double_underscores_do_not_produce_blank_words(self) -> None:
        assert beautify_tool_name("symbol__search") == "Symbol Search"

    def test_name_that_is_only_a_prefix_falls_back_to_raw(self) -> None:
        # Stripping "get_" leaves nothing, so the raw name is kept rather than
        # rendering an empty tool label.
        assert beautify_tool_name("get_") == "get_"

    def test_only_a_leading_prefix_is_stripped(self) -> None:
        assert beautify_tool_name("get_get_price") == "Get Price"


class TestSummarizeArgs:
    @pytest.mark.parametrize("args", [None, {}, "", 0])
    def test_empty_args_render_nothing(self, args: object) -> None:
        assert summarize_args(args) == ""  # type: ignore[arg-type]

    def test_string_args_pass_through(self) -> None:
        assert summarize_args("AAPL") == "AAPL"

    def test_non_mapping_non_string_is_stringified(self) -> None:
        assert summarize_args(["AAPL", "MSFT"]) == "['AAPL', 'MSFT']"  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "key", ["query", "prompt", "url", "symbol", "ticker", "code"]
    )
    def test_priority_keys_are_quoted_and_win_over_others(self, key: str) -> None:
        assert summarize_args({"other": "x", key: "AAPL"}) == '"AAPL"'

    def test_blank_priority_value_falls_back_to_pair_rendering(self) -> None:
        assert summarize_args({"query": "", "limit": 5}) == "query=, limit=5"

    def test_remaining_keys_render_as_key_value_pairs(self) -> None:
        assert summarize_args({"limit": 5, "window": "30d"}) == "limit=5, window=30d"

    def test_long_priority_value_is_truncated_with_ellipsis(self) -> None:
        result = summarize_args({"query": "x" * 200}, max_len=20)
        assert result.startswith('"xxx') and result.endswith('…"')
        # Two characters of the budget are spent on the surrounding quotes.
        assert len(result) == 20

    def test_overflowing_pair_list_is_elided(self) -> None:
        result = summarize_args({"a": "1", "b": "2", "c": "3"}, max_len=10)
        assert result.endswith("…")
        assert "c=3" not in result

    @pytest.mark.parametrize(
        ("value", "max_len", "expected"),
        [("abc", 3, "abc"), ("abcd", 3, "ab…"), ("abcd", 1, "…"), ("abcd", 0, "…")],
    )
    def test_truncate_edge_cases(self, value: str, max_len: int, expected: str) -> None:
        assert stream._truncate(value, max_len) == expected


class TestToolCall:
    def test_duration_is_none_while_the_call_is_in_flight(self) -> None:
        assert ToolCall(name="get_price", args=None).duration_ms is None

    def test_duration_is_computed_from_the_monotonic_endpoints(self) -> None:
        call = ToolCall(name="get_price", args=None, started_at=10.0, finished_at=11.25)
        assert call.duration_ms == 1250


class TestThinkingSpinner:
    def test_render_shows_verb_and_elapsed_clock(self, console: Console) -> None:
        spinner = ThinkingSpinner(console)
        spinner._state.verb = "Pondering…"
        spinner._state.started_at = spinner._state.started_at - 1.5
        plain = spinner._render().plain
        assert "Pondering…" in plain
        assert "1.5s" in plain

    def test_extra_suffix_is_appended(self, console: Console) -> None:
        spinner = ThinkingSpinner(console)
        spinner.set_extra("1.2k tokens")
        assert "· 1.2k tokens" in spinner._render().plain

    def test_start_is_idempotent_and_stop_clears_the_live_area(
        self, console: Console
    ) -> None:
        spinner = ThinkingSpinner(console)
        spinner.start(verb="Analyzing…")
        live = spinner._live
        assert live is not None
        spinner.start(verb="Ignored…")  # second start must not replace the Live
        assert spinner._live is live
        assert spinner._state.verb == "Analyzing…"
        spinner.stop()
        assert spinner._live is None
        assert spinner._state.stopped is True

    def test_start_rerolls_the_verb_when_none_is_supplied(
        self, console: Console, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(stream, "pick_thinking_verb", lambda: "Rerolled…")
        spinner = ThinkingSpinner(console)
        spinner.start()
        try:
            assert spinner._state.verb == "Rerolled…"
        finally:
            spinner.stop()

    def test_stop_swallows_errors_from_a_racing_live_shutdown(
        self, console: Console
    ) -> None:
        spinner = ThinkingSpinner(console)
        spinner.start()

        def boom() -> None:
            raise RuntimeError("rich shutdown race")

        assert spinner._live is not None
        spinner._live.stop = boom  # type: ignore[method-assign]
        spinner.stop()
        assert spinner._live is None

    def test_pause_restarts_a_running_spinner(self, console: Console) -> None:
        spinner = ThinkingSpinner(console)
        spinner.start()
        try:
            with spinner.pause():
                assert spinner._live is None
                assert spinner._state.paused is True
            assert spinner._live is not None
            assert spinner._state.paused is False
        finally:
            spinner.stop()

    def test_pause_is_a_no_op_when_never_started(self, console: Console) -> None:
        spinner = ThinkingSpinner(console)
        with spinner.pause():
            pass
        assert spinner._live is None

    def test_pause_does_not_resurrect_a_spinner_stopped_inside_the_block(
        self, console: Console
    ) -> None:
        spinner = ThinkingSpinner(console)
        spinner.start()
        with spinner.pause():
            spinner.stop()
        assert spinner._live is None


class TestStreamRenderer:
    def test_unknown_mode_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown StreamRenderer mode"):
            StreamRenderer(mode="dashboard")

    def test_mode_defaults_to_single(self, console: Console) -> None:
        assert StreamRenderer(console=console).mode == "single"

    def test_swarm_turn_does_not_start_a_spinner(self, console: Console) -> None:
        renderer = StreamRenderer(mode="swarm", console=console)
        with renderer.turn() as active:
            assert active is renderer
            assert renderer._spinner is None

    def test_single_turn_starts_and_tears_down_the_spinner(
        self, console: Console
    ) -> None:
        renderer = StreamRenderer(console=console)
        with renderer.turn(verb="Analyzing…") as active:
            assert active is renderer
            assert renderer._spinner is not None
            renderer.on_tool_start("get_price", {"symbol": "AAPL"})
        assert renderer._spinner is None
        assert renderer._active_calls == {}

    def test_tool_line_is_emitted_only_once_the_call_finishes(
        self, console: Console
    ) -> None:
        renderer = StreamRenderer(console=console)
        renderer.on_tool_start("get_market_data", {"symbol": "AAPL"})
        assert output(console) == ""
        renderer.on_tool_end("get_market_data", summary="120 bars")
        line = output(console)
        assert "Market Data" in line
        assert '("AAPL")' in line
        assert "120 bars" in line
        assert renderer._active_calls == {}

    def test_tool_end_without_a_matching_start_still_prints(
        self, console: Console
    ) -> None:
        renderer = StreamRenderer(console=console)
        renderer.on_tool_end("run_backtest", summary="done")
        line = output(console)
        assert "Backtest" in line
        assert "done" in line
        # No recorded start means no argument preview to show.
        assert "(" not in line

    def test_non_dict_non_string_args_are_dropped_from_the_line(
        self, console: Console
    ) -> None:
        renderer = StreamRenderer(console=console)
        renderer.on_tool_start("get_price", 42)  # type: ignore[arg-type]
        renderer.on_tool_end("get_price")
        assert "(" not in output(console)

    def test_tool_line_pauses_the_spinner_before_printing(
        self, console: Console
    ) -> None:
        renderer = StreamRenderer(console=console)
        with renderer.turn():
            spinner = renderer._spinner
            assert spinner is not None
            paused_states: list[bool] = []
            original_print = console.print

            def record(*args: object, **kwargs: object) -> None:
                paused_states.append(spinner._live is None)
                original_print(*args, **kwargs)  # type: ignore[arg-type]

            console.print = record  # type: ignore[method-assign]
            try:
                renderer.on_tool_start("get_price", {"symbol": "AAPL"})
                renderer.on_tool_end("get_price")
            finally:
                console.print = original_print  # type: ignore[method-assign]
        assert paused_states == [True]

    def test_print_answer_indents_continuation_lines(self, console: Console) -> None:
        renderer = StreamRenderer(console=console)
        renderer.print_answer("first line\nsecond line")
        lines = output(console).splitlines()
        assert lines[0].startswith("● first line")
        assert lines[1] == "  second line"

    def test_print_answer_tolerates_an_empty_body(self, console: Console) -> None:
        renderer = StreamRenderer(console=console)
        renderer.print_answer("")
        assert output(console).splitlines()[0].strip() == "●"

    def test_print_answer_stops_the_spinner(self, console: Console) -> None:
        renderer = StreamRenderer(console=console)
        with renderer.turn():
            renderer.print_answer("done")
            assert renderer._spinner is None

    def test_footer_renders_every_optional_metric(self, console: Console) -> None:
        renderer = StreamRenderer(console=console)
        renderer.print_footer(
            run_id="run-1",
            tool_count=3,
            duration_ms=4_100,
            token_count=1_200,
            cost=0.003,
        )
        line = output(console)
        assert "/show run-1" in line
        assert "3 tool calls" in line
        assert "4.1s" in line
        assert "1.2k tokens" in line
        assert "$0.003" in line

    def test_footer_singularizes_one_tool_call_and_omits_missing_metrics(
        self, console: Console
    ) -> None:
        renderer = StreamRenderer(console=console)
        renderer.print_footer(
            run_id="run-2",
            tool_count=1,
            duration_ms=None,
            token_count=None,
            cost=None,
        )
        line = output(console)
        assert "1 tool call" in line and "tool calls" not in line
        assert "tokens" not in line
        assert "$" not in line
        assert "—" in line
