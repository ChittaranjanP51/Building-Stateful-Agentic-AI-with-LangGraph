"""The translation check: plain-code comparisons, the reviewer's verdict, and the CLI."""

import pytest

from content_engine import cli
from content_engine.graphs import build_blog_graph
from content_engine.graphs.blog.review import find_mismatches, parse_verdict
from tests.fakes import FunctionChatModel, last_text

DRAFT = "We ran 59 tests.\n\n## Setup\n\nIt took 10,000 ms.\n\n## Results\n\nUp by 7.5%."


def build_graph(translation, verdict):
    """A blog graph whose fake model returns this translation and this review."""

    def responder(messages):
        prompt = last_text(messages)
        if prompt.startswith("Brainstorm"):
            return "Testing agents"
        if prompt.startswith("Write a blog post"):
            return DRAFT
        if prompt.startswith("Translate"):
            return translation if "\n\nWe ran" in prompt else "Tester des agents"
        return verdict

    return build_blog_graph(FunctionChatModel(responder=responder, calls=[]))


# --- Sections and numbers ----------------------------------------------------
@pytest.mark.parametrize(
    ("original", "translation"),
    [
        ("10,000 users", "10.000 Nutzer"),  # German
        ("10,000 users", "10 000 utilisateurs"),  # French, plain space
        ("1,000.5 ms", "1\u202f000,5 ms"),  # French, narrow no-break space
        ("59 tests, up 7.5%", "५९ परीक्षण, ७.५% अधिक"),  # Hindi digits
        ("100,000 rows", "1,00,000 पंक्तियाँ"),  # Indian grouping
        ("1,000.5 ms", "\u0661\u066c\u0660\u0660\u0660\u066b\u0665"),  # Arabic
        ("59 tests", "59 个测试"),
        ("two agents", "2 agents"),  # a word written as a digit isn't a problem
        ("In 2024 500 users joined.", "En 2024, 500 personnes."),
    ],
)
def test_same_numbers_in_another_format(original, translation):
    assert find_mismatches(original, translation) == []


@pytest.mark.parametrize(
    ("original", "translation", "missing", "added"),
    [
        ("59 tests", "95 tests", "59", "95"),
        ("up 7.5%", "plus 75 %", "7.5", "75"),
        ("10,000 users", "1,000 utilisateurs", "10000", "1000"),
    ],
)
def test_changed_number_is_reported(original, translation, missing, added):
    assert find_mismatches(original, translation) == [
        f"Numbers missing from the translation: {missing}. "
        f"Numbers only in the translation: {added}."
    ]


def test_dropped_section_is_reported():
    translation = DRAFT.split("\n\n## Results")[0] + "\n\n7.5%"
    assert find_mismatches(DRAFT, translation) == [
        "Section headings: 2 in the original, 1 in the translation."
    ]


def test_comments_in_code_are_not_sections():
    original = "## Setup\n\n```bash\n## install\nuv sync\n```"
    translation = "## Installation\n\n```bash\n# installer\nuv sync\n```"
    assert find_mismatches(original, translation) == []


# --- The reviewer's answer -----------------------------------------------------
@pytest.mark.parametrize("answer", ["PASS", "pass", "**PASS**", "\nPASS.\n"])
def test_clear_pass(answer):
    assert parse_verdict(answer) == []


@pytest.mark.parametrize(
    ("answer", "notes"),
    [
        ("FAIL\n- One.\n* **Two** words.", ["One.", "**Two** words."]),
        ("FAIL: the intro is gone", ["FAIL: the intro is gone"]),
        ("PASS, but one line is gone", ["PASS, but one line is gone"]),
        ("This does not pass.", ["This does not pass."]),
    ],
)
def test_anything_else_is_a_problem(answer, notes):
    assert parse_verdict(answer) == notes


@pytest.mark.parametrize("answer", ["", "FAIL"])
def test_fail_always_has_a_note(answer):
    assert len(parse_verdict(answer)) == 1


# --- In the workflow -----------------------------------------------------------
def test_code_checks_overrule_a_pass_from_the_model():
    state = build_graph(DRAFT.replace("59", "95"), "PASS").invoke(
        {"topic": "x", "language": "French"}
    )
    assert state["review_passed"] is False
    assert "59" in state["review_notes"][0]
    assert "95 tests" in state["final_content"]  # reported, never rewritten


def test_model_can_fail_a_translation_the_code_accepts():
    state = build_graph(DRAFT, "FAIL\n- The intro says the opposite.").invoke(
        {"topic": "x", "language": "French"}
    )
    assert state["review_passed"] is False
    assert state["review_notes"] == ["The intro says the opposite."]


def test_cli_prints_the_notes_and_still_writes_the_post(monkeypatch, capsys, tmp_path):
    graph = build_graph(DRAFT, "FAIL\n- The intro says the opposite.")
    monkeypatch.setattr(cli, "get_llm", lambda **kwargs: None)
    monkeypatch.setattr(cli, "build_blog_graph", lambda llm: graph)
    out = tmp_path / "post.md"

    cli.main(["x", "--language", "French", "-o", str(out)])

    assert "- The intro says the opposite." in capsys.readouterr().err
    assert out.read_text(encoding="utf-8").startswith("# Tester des agents")
