"""The aggregation argument of to_<freq>/resample must honour the documented syntax.

reference.md:225/:635 say a second argument overrides the kind default, and :230 names the
aggregation library as bare tokens (`sum`, `mean`, ..., `quantile(q)`). Before this was fixed
only a QUOTED string was honoured; a bare name silently fell through to the kind default
(to_<freq>) or crashed with a raw TypeError (resample).
"""
import datetime as dt

import polars as pl
import pytest

from trail.compiler import compile_model
from trail.pipeline import prepare
from trail.validate import validate

# one entity, four quarters of a `flow` field: kind default is sum=100, mean=25, max=40
_Q = pl.DataFrame({
    "entity": ["A"] * 4,
    "time": [dt.datetime(2023, 3, 31), dt.datetime(2023, 6, 30),
             dt.datetime(2023, 9, 30), dt.datetime(2023, 12, 31)],
    "income.revenue": [10.0, 20.0, 30.0, 40.0],
}).with_columns(pl.col("time").cast(pl.Datetime("us")))


def _run(expr: str) -> float:
    program = prepare(f"model m at annual {{ export v = {expr} }}")
    model = next(d for d in program.decls if isinstance(d, type(program.decls[0])) and
                 type(d).__name__ == "ModelDecl")
    return compile_model(model, {}).run(_Q)["v"].to_list()[0]


@pytest.mark.parametrize("agg,expected", [
    ("mean", 25.0), ("max", 40.0), ("min", 10.0), ("sum", 100.0), ("first", 10.0),
])
def test_to_annual_honours_a_bare_aggregation_name(agg, expected):
    assert _run(f"to_annual(income.revenue, {agg})") == pytest.approx(expected)


def test_to_annual_bare_and_quoted_agg_agree():
    assert _run("to_annual(income.revenue, mean)") == _run('to_annual(income.revenue, "mean")')


def test_to_annual_honours_parameterised_quantile():
    assert _run("to_annual(income.revenue, quantile(0.5))") == pytest.approx(25.0)
    assert _run("to_annual(income.revenue, quantile(0.0))") == pytest.approx(10.0)


def test_resample_honours_a_bare_aggregation_name():
    assert _run('resample(income.revenue, "annual", mean)') == pytest.approx(25.0)


def test_to_annual_without_agg_still_uses_the_kind_default():
    assert _run("to_annual(income.revenue)") == pytest.approx(100.0)  # flow -> sum


def _codes(src: str) -> set[str]:
    return {i.code for i in validate(prepare(src))}


def test_unknown_bare_aggregation_is_rejected_by_validate():
    # the whole point: a typo'd BARE name used to fall through to the kind default in silence
    assert "E-AGG-UNKNOWN" in _codes(
        "model m at annual { export v = to_annual(income.revenue, banana) }")


def test_unknown_aggregation_rejected_for_resample_too():
    assert "E-AGG-UNKNOWN" in _codes(
        'model m at annual { export v = resample(income.revenue, "annual", banana) }')


def test_known_bare_aggregations_validate_clean():
    for agg in ("mean", "max", "quantile(0.5)"):
        assert "E-AGG-UNKNOWN" not in _codes(
            f"model m at annual {{ export v = to_annual(income.revenue, {agg}) }}")


def test_normal_pdf_is_shipped_and_computes():
    # function-catalog.md listed normal_pdf as tier D but no stdlib def existed, so it passed
    # macro expansion and died at run time with a raw KeyError("no builder for function ...")
    out = _run("normal_pdf(0.0) + 0 * income.revenue")
    assert out == pytest.approx(1 / (2 * 3.141592653589793) ** 0.5)  # 1/sqrt(2*pi)
