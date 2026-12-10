"""A bare expression's result column is named after the expression, not `__repl_result`.

`__repl_result` was an internal placeholder that reached every REPL table and the
published walkthrough's captures. An assignment already names its column after its
target (`margin = ...` yields a `margin` column); a bare expression now does the
equivalent and echoes what was typed.
"""
from __future__ import annotations

from trail.repl.session import ReplSession


def label(text: str) -> str:
    """The name of the value column the session returns for `text`."""
    result = ReplSession().process_input(text)
    assert not result.is_error, result.message
    assert result.value.columns[:2] == ["entity", "time"]
    return result.value.columns[2]


def test_field_reference_is_named_after_the_field():
    assert label("income.revenue") == "income.revenue"


def test_compound_expression_echoes_the_input():
    assert label("income.revenue / balance.total_assets") == "income.revenue / balance.total_assets"


def test_whitespace_is_collapsed():
    assert label("income.revenue   /    balance.total_assets") == (
        "income.revenue / balance.total_assets")


def test_a_multiline_expression_becomes_one_line():
    assert label("income.revenue /\n  balance.total_assets") == (
        "income.revenue / balance.total_assets")


def test_a_long_expression_is_truncated_rather_than_widening_the_table():
    text = ("income.revenue + income.cogs + income.gross_profit + income.net_income "
            "+ income.operating_income")
    got = label(text)
    assert len(got) == 40
    assert got.endswith("…")
    assert text.startswith(got[:-1])


def test_no_internal_placeholder_survives():
    assert "__repl" not in label("income.revenue * 2")


def test_a_label_colliding_with_an_index_column_is_disambiguated():
    # `entity` is a legal bare expression; renaming onto the index column would crash
    assert label("entity") == "entity (value)"
    assert label("time") == "time (value)"


def test_assignment_still_names_the_column_after_its_target():
    result = ReplSession().process_input("margin = income.operating_income / income.revenue")
    assert not result.is_error, result.message
    assert result.value.columns == ["entity", "time", "margin"]
