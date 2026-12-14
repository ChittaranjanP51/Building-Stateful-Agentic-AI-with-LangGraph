import httpx
import pytest

from content_engine.graphs.tool_agent.tools import (
    calculator,
    get_current_datetime,
    text_statistics,
    wikipedia_search,
)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(1200 * 0.15) / 3", "60.0"),
        ("2 ** 10", "1024"),
        ("-7 // 2", "-4"),
        ("sqrt(16) + abs(-1)", "5.0"),
        ("round(pi, 2)", "3.14"),
    ],
)
def test_calculator(expression, expected):
    assert calculator.invoke({"expression": expression}) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('x')",
        "1 / 0",
        "9 ** 99999",
        "(9 ** 999) ** 999",
        "2 +",
        "True + 1",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression):
    assert calculator.invoke({"expression": expression}).startswith("Error")


def test_datetime_tool():
    assert "UTC" in get_current_datetime.invoke({"timezone": "UTC"})
    assert get_current_datetime.invoke({"timezone": "Mars/Base"}).startswith("Error")


def test_text_statistics():
    result = text_statistics.invoke({"text": "One two three. Four five!"})
    assert "words=5" in result
    assert "sentences=2" in result


def test_wikipedia_search_formats_results(monkeypatch):
    payload = {
        "query": {
            "pages": {
                "2": {"title": "Second", "index": 2, "extract": "B"},
                "1": {"title": "First", "index": 1, "extract": "A"},
            }
        }
    }
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **k: httpx.Response(
            200, json=payload, request=httpx.Request("GET", "https://x")
        ),
    )
    assert wikipedia_search.invoke({"query": "anything"}) == "## First\nA\n\n## Second\nB"


def test_wikipedia_search_reports_http_errors(monkeypatch):
    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", fail)
    assert wikipedia_search.invoke({"query": "anything"}).startswith("Error")
