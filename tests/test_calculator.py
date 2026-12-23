"""Tests for the sandboxed AST financial calculator."""

from __future__ import annotations

import pytest

from finsight.tools.calculator import UnsafeExpressionError, calculate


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
