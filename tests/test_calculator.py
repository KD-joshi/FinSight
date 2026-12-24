"""Tests for the sandboxed AST financial calculator."""

from __future__ import annotations

import pytest

from finsight.tools.calculator import (
    UnsafeExpressionError,
    calculate,
    maybe_evaluate_query_math,
)


def test_arithmetic_and_finance_helpers():
    assert calculate("(100 - 40) / 100").value == 0.6
    assert calculate("pct_change(200, 250)").value == 25.0
    assert calculate("margin(46.2, 100)").value == 46.2
    assert calculate("ratio(150, 100)").value == 1.5
    assert calculate("fcf(118, -10)").value == 108.0
    assert calculate("fcf(118, 10)").value == 108.0
    assert pytest.approx(calculate("cagr(100, 121, 2)").value, rel=1e-4) == 10.0


def test_division_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        calculate("10 / 0")
    with pytest.raises(ZeroDivisionError):
        calculate("pct_change(0, 100)")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "2 ** 500",
        "True + 1",
        "abs(x=-1)",
        "(1, 2)",
        "",
    ],
)
def test_unsafe_expressions_are_blocked(bad_expr):
    with pytest.raises(UnsafeExpressionError):
        calculate(bad_expr)


def test_maybe_evaluate_query_math_handles_formulas_and_dcf():
    res_fn = maybe_evaluate_query_math("What is pct_change(200, 250)?")
    assert res_fn is not None and res_fn.value == 25.0

    res_calc = maybe_evaluate_query_math("Calculate (9 - 3) / (9 - 4)")
    assert res_calc is not None and res_calc.value == 1.2

    res_dcf_g = maybe_evaluate_query_math(
        "With a WACC of 9%, how does increasing the perpetual growth rate (g) from 3% to 4% affect terminal value?"
    )
    assert res_dcf_g is not None and res_dcf_g.value == 20.0
    assert "6%" in res_dcf_g.formula_summary and "5%" in res_dcf_g.formula_summary

    res_dcf_w = maybe_evaluate_query_math(
        "How does lowering WACC from 7% to 6.5% affect terminal value with a 2.5% perpetual growth rate?"
    )
    assert res_dcf_w is not None and res_dcf_w.value == 12.5

    assert maybe_evaluate_query_math("What was Apple's revenue in FY2024?") is None
