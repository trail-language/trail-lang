import pytest
from lark.exceptions import UnexpectedInput

from trail.parser import parse_program
from trail.validate import validate


def codes(src):
    return [i.code for i in validate(parse_program(src))]


def test_unknown_field_and_function():
    assert "E-FIELD-UNKNOWN" in codes("model m { a = income.bogus }")
    assert "E-FUNC-UNKNOWN" in codes("model m { a = frobnicate(income.revenue) }")


def test_arity():
    assert "E-FUNC-ARITY" in codes("model m { a = lag(income.revenue) }")  # lag needs 2 args


def test_unknown_aggregation_errors():
    assert "E-AGG-UNKNOWN" in codes('model m { a = resample(income.revenue, "annual", "avg") }')
    assert "E-AGG-UNKNOWN" in codes('model m { a = to_annual(income.revenue, "avg") }')
    assert "E-AGG-UNKNOWN" in codes('model m { a = to_annual(income.revenue, 3) }')  # non-string agg


def test_unknown_frequency_errors():
    assert "E-FREQ-UNKNOWN" in codes('model m { a = resample(income.revenue, "yearly", "sum") }')


def test_valid_freq_and_agg_pass():
    assert "E-AGG-UNKNOWN" not in codes('model m { a = resample(income.revenue, "annual", "sum") }')
    assert "E-FREQ-UNKNOWN" not in codes('model m { a = resample(income.revenue, "annual", "sum") }')
    assert "E-AGG-UNKNOWN" not in codes('model m { a = to_annual(income.revenue, "mean") }')


def test_undefined_name():
    assert "E-NAME-UNDEFINED" in codes("model m { a = b + 1 }")
    assert codes("model m { b = 1\n a = b + 1 }") == []


def test_source_pin_is_no_longer_a_validation_error():
    # `@ source` pins are live (per-cell coalescing phase); source-name existence is a loader
    # (config-dependent) check now, not a static validation error.
    cs = codes("model m { a = income.revenue @ fmp }")
    assert "E-PIN-UNSUPPORTED" not in cs and "E-FIELD-UNKNOWN" not in cs


def test_score_non_literal_value_is_parse_error():
    # Grammar enforces numeric score values, so a name value fails at parse time.
    with pytest.raises(UnexpectedInput):
        parse_program("model m { x = income.revenue\n score s weight 1 { x if x > 1\n else 0 } }")


def test_unknown_universe():
    assert "E-UNIVERSE-UNKNOWN" in codes("universe u = stocks\nmodel m on nowhere { a = 1 }")


def test_stock_flow_lint():
    assert "W-KIND-STOCK-FLOW" in codes("model m { t = income.revenue / balance.inventory }")
    assert "W-KIND-STOCK-FLOW" not in codes("model m { t = income.revenue / avg2(balance.inventory) }")


def test_name_rebound():
    assert "E-NAME-REBOUND" in codes("model m { a = 1\n a = 2 }")
    assert "E-NAME-REBOUND" in codes("model m { a = 1 }\nmodel m { b = 2 }")


def test_omitted_on_with_multiple_universes():
    src = "universe u1 = stocks\nuniverse u2 = stocks\nmodel m { a = 1 }"
    assert "E-UNIVERSE-UNKNOWN" in codes(src)
    assert "E-UNIVERSE-UNKNOWN" not in codes("universe u1 = stocks\nmodel m { a = 1 }")


def test_fwd_return_only_in_learn():
    assert "E-FWD-CONTEXT" in codes("model m { a = fwd_return(12) }")


def test_median_deferred_warns():
    assert "W-MEDIAN-DEFERRED" in codes("model m { on_missing median\n a = income.revenue }")


def test_nonannual_frequency_is_supported():
    # frequency drives cross-source alignment (phase 4); it is no longer a deferred warning
    assert "W-PERIOD-DEFERRED" not in codes("model m at monthly { a = income.revenue }")
    assert "W-PERIOD-DEFERRED" not in codes("signal s at quarterly = income.revenue")


def test_deferred_declarations_are_reported_not_silently_accepted():
    # strategy/backtest/learn parse into an OpaqueDecl whose body is discarded (post-1.0).
    # validate must SAY so: the MCP guide tells agents to trust `validate` before handing a
    # user an expression, so silence here ships a program that cannot run.
    issues = validate(parse_program("strategy s { rebalance annual }"))
    assert "W-PHASE-DEFERRED" in {i.code for i in issues}
    assert all(i.severity == "warning" for i in issues if i.code == "W-PHASE-DEFERRED")


def test_deferred_warning_names_the_declaration():
    prog = parse_program("backtest b from 2020-01 to 2024-01 { pit_lag 45d }")
    msg = next(i.message for i in validate(prog) if i.code == "W-PHASE-DEFERRED")
    assert "backtest" in msg and "b" in msg


def test_a_normal_model_gets_no_deferred_warning():
    assert "W-PHASE-DEFERRED" not in codes("model m { export v = income.revenue }")
