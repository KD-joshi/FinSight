"""Sandboxed AST financial calculator (never uses eval/exec)."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass

_MAX_ABS_EXPONENT = 100
_MAX_EXPRESSION_LENGTH = 500


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed syntax or unsafe operations."""


@dataclass(frozen=True)
class CalculationResult:
    expression: str
    value: float
    formula_summary: str


def _safe_div(a: float, b: float) -> float:
    if b == 0:
        raise ZeroDivisionError("Division by zero.")
    return a / b


def _safe_pow(a: float, b: float) -> float:
    if abs(b) > _MAX_ABS_EXPONENT:
        raise UnsafeExpressionError(f"Exponent {b} exceeds safe limit ({_MAX_ABS_EXPONENT}).")
    if a < 0 and not float(b).is_integer():
        raise UnsafeExpressionError("Fractional exponent of negative number is not supported.")
    return float(a**b)


def pct_change(old_value: float, new_value: float) -> float:
    """Percentage change from ``old_value`` to ``new_value`` (returns percentage points)."""
    if old_value == 0:
        raise ZeroDivisionError("Cannot compute percentage change from zero.")
    return ((new_value - old_value) / abs(old_value)) * 100.0


def margin(part: float, total: float) -> float:
    """Compute margin percentage ``(part / total) * 100``."""
    return _safe_div(part, total) * 100.0


def ratio(numerator: float, denominator: float) -> float:
    """Compute a financial ratio ``numerator / denominator``."""
    return _safe_div(numerator, denominator)


def cagr(start_value: float, end_value: float, years: float) -> float:
    """Compound annual growth rate percentage over ``years``."""
    if start_value <= 0 or end_value <= 0:
        raise ValueError("CAGR requires positive start and end values.")
    if years <= 0:
        raise ValueError("CAGR requires years > 0.")
    return ((end_value / start_value) ** (1.0 / years) - 1.0) * 100.0


def fcf(operating_cash_flow: float, capex: float) -> float:
    """Free cash flow given operating cash flow and capital expenditures.

    Uses ``abs(capex)`` because filings report CapEx inconsistently as
    either a positive outflow or a negative cash-flow line item.
    """
    return operating_cash_flow - abs(capex)


_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _safe_div,
    ast.Pow: _safe_pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log10,
    "ln": math.log,
    "pct_change": pct_change,
    "margin": margin,
    "ratio": ratio,
    "cagr": cagr,
    "fcf": fcf,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError(f"Unsupported literal: {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Unsupported operator: {type(node.op).__name__}")
        return float(op_fn(_eval_node(node.left), _eval_node(node.right)))
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_node(node.operand)))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise UnsafeExpressionError("Only approved math/finance functions may be called.")
        if node.keywords:
            raise UnsafeExpressionError("Keyword arguments are not supported.")
        args = [_eval_node(arg) for arg in node.args]
        result = _ALLOWED_FUNCS[node.func.id](*args)
        if not math.isfinite(result):
            raise ValueError("Calculation produced a non-finite result.")
        return float(result)
    raise UnsafeExpressionError(f"Disallowed expression node: {type(node).__name__}")


def calculate(expression: str, *, decimals: int = 4) -> CalculationResult:
    """Safely evaluate an arithmetic or financial formula expression."""
    cleaned = (expression or "").strip()
    if not cleaned:
        raise UnsafeExpressionError("Expression cannot be empty.")
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise UnsafeExpressionError("Expression exceeds maximum length.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {exc}") from exc

    value = _eval_node(tree)
    if not math.isfinite(value):
        raise ValueError("Calculation produced a non-finite result.")
    rounded = round(value, decimals)
    return CalculationResult(
        expression=cleaned,
        value=rounded,
        formula_summary=f"{cleaned} = {rounded}",
    )


_EXPLICIT_FUNC_RE = re.compile(
    r"\b((?:pct_change|margin|ratio|cagr|fcf|abs|round|min|max|sqrt|log|ln)\s*\([^()]{1,120}\))",
    re.IGNORECASE,
)
_EXPLICIT_CALC_RE = re.compile(
    r"\b(?:calculate|compute|evaluate)\s*[:=]?\s*([0-9\s.+\-*/()^]+)",
    re.IGNORECASE,
)
_DCF_WACC_FIXED_RE = re.compile(
    r"wacc[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%.*?(?:growth\s*rate|\bg\b)[^0-9]{0,25}from\s*(\d+(?:\.\d+)?)\s*%\s*to\s*(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE | re.DOTALL,
)
_DCF_WACC_SHIFT_RE = re.compile(
    r"wacc[^0-9]{0,25}from\s*(\d+(?:\.\d+)?)\s*%\s*to\s*(\d+(?:\.\d+)?)\s*%.*?"
    r"(?:(?:growth\s*rate|\bg\b)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:perpetual\s+|terminal\s+)?growth\s*rate)",
    re.IGNORECASE | re.DOTALL,
)


def maybe_evaluate_query_math(question: str) -> CalculationResult | None:
    """Detect and deterministically evaluate explicit math/DCF queries via AST."""
    text = (question or "").strip()
    if not text:
        return None

    fn_match = _EXPLICIT_FUNC_RE.search(text)
    if fn_match:
        expr = fn_match.group(1)
        expr_norm = re.sub(r"^[A-Za-z_]+", lambda m: m.group(0).lower(), expr)
        try:
            return calculate(expr_norm)
        except (UnsafeExpressionError, ValueError, ZeroDivisionError):
            return None

    calc_match = _EXPLICIT_CALC_RE.search(text)
    if calc_match:
        raw_expr = calc_match.group(1).strip().replace("^", "**")
        if re.search(r"[+\-*/]", raw_expr):
            try:
                return calculate(raw_expr)
            except (UnsafeExpressionError, ValueError, ZeroDivisionError):
                return None

    # Gordon Growth DCF terminal value sensitivity: TV ~ 1 / (WACC - g)
    dcf_g = _DCF_WACC_FIXED_RE.search(text)
    if dcf_g:
        wacc, g1, g2 = (float(x) for x in dcf_g.groups())
        d1, d2 = wacc - g1, wacc - g2
        if d1 > 0 and d2 > 0:
            pct = round(pct_change(1.0 / d1, 1.0 / d2), 2)
            return CalculationResult(
                expression=f"DCF_TV_shift(WACC={wacc}%, g={g1}%->{g2}%)",
                value=pct,
                formula_summary=(
                    f"Denominator (WACC - g) changes from {d1:g}% to {d2:g}%; "
                    f"terminal value changes by {pct:+g}% (pct_change(1/{d1:g}, 1/{d2:g}) = {pct:g}%)."
                ),
            )

    dcf_w = _DCF_WACC_SHIFT_RE.search(text)
    if dcf_w:
        w1 = float(dcf_w.group(1))
        w2 = float(dcf_w.group(2))
        g_val = float(dcf_w.group(3) or dcf_w.group(4))
        d1, d2 = w1 - g_val, w2 - g_val
        if d1 > 0 and d2 > 0:
            pct = round(pct_change(1.0 / d1, 1.0 / d2), 2)
            return CalculationResult(
                expression=f"DCF_TV_shift(WACC={w1}%->{w2}%, g={g_val}%)",
                value=pct,
                formula_summary=(
                    f"Denominator (WACC - g) changes from {d1:g}% to {d2:g}%; "
                    f"terminal value changes by {pct:+g}% (pct_change(1/{d1:g}, 1/{d2:g}) = {pct:g}%)."
                ),
            )

    return None
