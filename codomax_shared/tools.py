"""Small, validated agent tools with no arbitrary code or network execution."""

from __future__ import annotations

import ast
import operator
import re
from datetime import datetime
from typing import Callable


def safe_calculate(expression: str) -> float | int:
    """Evaluate basic arithmetic only; names, calls, and other syntax are rejected."""
    operators: dict[type[ast.operator], Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }

    def evaluate(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent magnitude is limited to 10.")
            if abs(left) > 1e12 or abs(right) > 1e12:
                raise ValueError("Operand magnitude is limited to 1e12.")
            return operators[type(node.op)](left, right)
        raise ValueError("Only numeric arithmetic (+, -, *, /, %, **, parentheses) is allowed.")

    if len(expression) > 120:
        raise ValueError("Expression is too long.")
    try:
        result = evaluate(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Invalid arithmetic expression: {exc}") from exc
    if not isinstance(result, (int, float)) or abs(result) > 1e15:
        raise ValueError("Result is outside the supported range.")
    return result


def current_datetime() -> str:
    """Return the local current date and time in ISO 8601 format."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def search_text(query: str, text: str, max_results: int = 5) -> list[str]:
    """Find matching lines in supplied text without accessing external resources."""
    if not query.strip() or max_results < 1:
        raise ValueError("Provide a search query and a positive result limit.")
    terms = set(re.findall(r"\w+", query.lower()))

    def normalized(token: str) -> str:
        return token[:6] if len(token) >= 6 else token

    terms = {normalized(term) for term in terms}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    ranked = sorted(
        (
            (
                len(terms & {normalized(token) for token in re.findall(r"\w+", line.lower())}),
                line,
            )
            for line in lines
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    return [line for score, line in ranked if score][:max_results]


TOOLS = {
    "calculator": safe_calculate,
    "current_datetime": current_datetime,
    "search_text": search_text,
}
