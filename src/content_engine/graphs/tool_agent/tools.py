"""Tools the reasoning agent can call. Each returns a string the model can read."""

import ast
import math
import operator
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Calculator: a safe arithmetic evaluator (no eval()).
# ---------------------------------------------------------------------------
_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    name: getattr(math, name)
    for name in ("sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan", "floor", "ceil")
} | {"abs": abs, "round": round}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000
_MAX_RESULT_DIGITS = 10_000


def _power_too_large(base: float, exponent: float) -> bool:
    """Refuse powers whose result would be huge enough to stall the process."""
    if abs(exponent) > _MAX_EXPONENT:
        return True
    if base in (0, 1, -1) or exponent <= 0:
        return False
    return exponent * math.log10(abs(base)) > _MAX_RESULT_DIGITS


def _evaluate(node: ast.AST) -> float:
    match node:
        case ast.Constant(value=int() | float() as value) if not isinstance(value, bool):
            return value
        case ast.Name(id=name) if name in _CONSTANTS:
            return _CONSTANTS[name]
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BIN_OPS:
            lhs, rhs = _evaluate(left), _evaluate(right)
            if isinstance(op, ast.Pow) and _power_too_large(lhs, rhs):
                raise ValueError("result is too large")
            return _BIN_OPS[type(op)](lhs, rhs)
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY_OPS:
            return _UNARY_OPS[type(op)](_evaluate(operand))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
            return _FUNCTIONS[name](*(_evaluate(arg) for arg in args))
    raise ValueError(f"unsupported expression: {ast.dump(node)[:80]}")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '(1200 * 0.15) / 3' or 'sqrt(2) * pi'.

    Supports + - * / // % ** and sqrt, log, log10, log2, exp, sin, cos, tan,
    floor, ceil, abs, round, pi, e.
    """
    try:
        result = _evaluate(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return f"Error: could not evaluate {expression!r}: {exc}"
    return str(result)


# ---------------------------------------------------------------------------
# Date and time
# ---------------------------------------------------------------------------
@tool
def get_current_datetime(timezone: str = "UTC") -> str:
    """Return the current date and time in an IANA timezone such as 'UTC' or 'Asia/Kolkata'."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Error: unknown timezone {timezone!r}. Use an IANA name like 'Europe/London'."
    return now.strftime("%A, %d %B %Y, %H:%M:%S %Z")


# ---------------------------------------------------------------------------
# Wikipedia search (public MediaWiki API, no key needed)
# ---------------------------------------------------------------------------
_WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
_USER_AGENT = "content-engine/0.1 (educational LangGraph project)"


@tool
def wikipedia_search(query: str) -> str:
    """Search English Wikipedia and return short summaries of the top 3 matching articles.

    Use this for facts, definitions, history and background on people, places or concepts.
    """
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 3,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": 3,
    }
    try:
        response = httpx.get(
            _WIKIPEDIA_API, params=params, headers={"User-Agent": _USER_AGENT}, timeout=10
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
    except (httpx.HTTPError, ValueError) as exc:
        return f"Error: Wikipedia request failed: {exc}"

    if not pages:
        return f"No Wikipedia articles found for {query!r}."
    results = sorted(pages.values(), key=lambda page: page.get("index", 0))
    return "\n\n".join(
        f"## {page['title']}\n{(page.get('extract') or '').strip()[:1200]}" for page in results
    )


# ---------------------------------------------------------------------------
# Content statistics
# ---------------------------------------------------------------------------
@tool
def text_statistics(text: str) -> str:
    """Count words, characters and sentences in a text and estimate its reading time."""
    words = len(text.split())
    sentences = sum(text.count(mark) for mark in ".!?") or (1 if words else 0)
    minutes = max(1, round(words / 200)) if words else 0
    return (
        f"words={words}, characters={len(text)}, sentences={sentences}, reading_time≈{minutes} min"
    )


DEFAULT_TOOLS = [calculator, get_current_datetime, wikipedia_search, text_statistics]
