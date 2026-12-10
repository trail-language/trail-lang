"""REPL input handling: multi-line statements and non-interactive (piped) stdin.

prompt_toolkit needs a TTY and submits one line per Enter, which made a `model { ... }`
body unenterable and piped input unusable. Statement grouping and the piped fallback
below are the engine for both; the interactive loop reuses the same grouping rule.
"""
from __future__ import annotations

import io

from trail.repl.loop import _statements, run_repl
from trail.repl.session import ReplSession


def test_single_line_statements_pass_through():
    assert list(_statements(["income.revenue", "a = 1"])) == ["income.revenue", "a = 1"]


def test_blank_lines_are_dropped():
    assert list(_statements(["", "  ", "income.revenue"])) == ["income.revenue"]


def test_braces_group_into_one_statement():
    lines = ["model m {", "  rev = income.revenue", "  export g = rev", "}", "g"]
    assert list(_statements(lines)) == [
        "model m {\n  rev = income.revenue\n  export g = rev\n}", "g"]


def test_braces_inside_a_string_do_not_open_a_block():
    assert list(_statements(['universe u { where income.revenue > 0 }'])) == [
        'universe u { where income.revenue > 0 }']
    assert list(_statements(['a = "{"', "b = 2"])) == ['a = "{"', "b = 2"]


def test_unterminated_block_is_still_emitted_at_eof():
    # so the parser reports the real error rather than the input vanishing
    assert list(_statements(["model m {"])) == ["model m {"]


def _pipe(monkeypatch, capsys, text: str) -> str:
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    run_repl(ReplSession())
    return capsys.readouterr().out


def test_piped_stdin_runs_statements(monkeypatch, capsys):
    out = _pipe(monkeypatch, capsys, "income.revenue\n")
    assert "48 rows" in out


def test_piped_stdin_runs_a_multiline_model(monkeypatch, capsys):
    out = _pipe(monkeypatch, capsys, "model m {\n  export g = income.revenue\n}\n")
    assert "48 rows" in out


def test_piped_stdin_reports_errors(monkeypatch, capsys):
    out = _pipe(monkeypatch, capsys, "nope.field\n")
    assert "Error" in out


def test_piped_row_count_matches_the_interactive_format(monkeypatch, capsys):
    # the interactive path prints "N rows × M cols"; piped output must not drift to "x"
    out = _pipe(monkeypatch, capsys, "income.revenue\n")
    assert "48 rows × 3 cols" in out
