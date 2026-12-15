"""The translation check: plain-code comparisons, the back-translation, the reviewer's
verdict, and the CLI."""

import pytest

from content_engine import cli
from content_engine.graphs import build_blog_graph
from content_engine.graphs.blog.review import (
    find_mismatches,
    find_negation_changes,
    parse_verdict,
)
from tests.fakes import FunctionChatModel, last_text

DRAFT = "We ran 59 tests.\n\n## Setup\n\nIt took 10,000 ms.\n\n## Results\n\nUp by 7.5%."
ORIGINAL = f"# Testing agents\n\n{DRAFT}"  # what the back-translation should match


def build_graph(translation, verdict, back_translation=ORIGINAL):
    """A blog graph whose fake model returns this translation, back-translation and review."""

    def responder(messages):
        prompt = last_text(messages)
        if prompt.startswith("Brainstorm"):
            return "Testing agents"
        if prompt.startswith("Write a blog post"):
            return DRAFT
        if prompt.startswith("Back-translate"):
            return back_translation
        if prompt.startswith("Translate"):
            return translation if "\n\nWe ran" in prompt else "Tester des agents"
        return verdict

    return build_blog_graph(FunctionChatModel(responder=responder, calls=[]))


# --- Structure and numbers ---------------------------------------------------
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


@pytest.mark.parametrize(
    ("original", "translation", "problem"),
    [
        (
            "Takeaways:\n\n- One\n- Two\n- Three",
            "Points clés :\n\n- Un\n- Deux",
            "List items: 3 in the original, 2 in the translation.",
        ),
        (
            "Run it:\n\n```bash\nuv sync\n```",
            "Lancez-le :",
            "Code blocks: 1 in the original, 0 in the translation.",
        ),
        (
            "See [the guide](https://docs.example.com/guide).",
            "Voir [le guide](https://docs.example.com/guia).",
            "Links missing from the translation: https://docs.example.com/guide. "
            "Links only in the translation: https://docs.example.com/guia.",
        ),
        (
            "Pass a `thread_id`.",
            "Passez un `id_de_fil`.",
            "Inline code missing from the translation: `thread_id`. "
            "Inline code only in the translation: `id_de_fil`.",
        ),
    ],
)
def test_lost_structure_links_and_code_are_reported(original, translation, problem):
    assert find_mismatches(original, translation) == [problem]


@pytest.mark.parametrize(
    ("original", "translation"),
    [
        ("1. Plan\n2. Build", "१. योजना\n२. निर्माण"),  # numbered list, Hindi digits
        ("Read https://example.com.", "Lisez https://example.com !"),  # end punctuation
        ("Set `LLM_PROVIDER`.", "Définissez `LLM_PROVIDER`."),
    ],
)
def test_kept_structure_links_and_code_pass(original, translation):
    assert find_mismatches(original, translation) == []


# --- Negations, through the back-translation -----------------------------------
@pytest.mark.parametrize(
    ("original", "back_translation"),
    [
        ("It isn't free. We never retry.", "It is not free. We do not ever retry."),
        ("Run it without a key.", "Run it with no key."),
        ("You cannot skip it.", "You can\u2019t skip it."),
    ],
)
def test_reworded_negations_are_fine(original, back_translation):
    assert find_negation_changes(original, back_translation) == []


def test_dropped_not_names_the_paragraph():
    original = "Caching is not free.\n\nIt saves money on every repeated prompt you send."
    back_translation = "Caching is free.\n\nIt saves money on every repeated prompt you send."
    assert find_negation_changes(original, back_translation) == [
        'Negations ("not", "never", "no" ...) in "Caching is not free.": '
        "1 in the original, 0 in the back-translation."
    ]


def test_added_not_quotes_the_start_of_a_long_paragraph():
    original = "- **Retries** are cheap when the cache already holds the answer."
    back_translation = "- **Retries** are not cheap when the cache already holds the answer."
    assert find_negation_changes(original, back_translation) == [
        'Negations ("not", "never", "no" ...) in "Retries are cheap when the cache…": '
        "0 in the original, 1 in the back-translation."
    ]


def test_paragraphs_that_dont_line_up_are_compared_as_a_whole():
    original = "Caching is not free.\n\nIt saves money."
    back_translation = "Caching is free. It saves money."
    assert find_negation_changes(original, back_translation) == [
        'Negations ("not", "never", "no" ...): 1 in the original, 0 in the back-translation.'
    ]


def test_code_is_not_checked_for_negations():
    original = "Check it:\n\n```python\nif not ok:\n    retry()\n```"
    back_translation = "Check it:\n\n```python\nif ok:\n    retry()\n```"
    assert find_negation_changes(original, back_translation) == []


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


def test_back_translation_catches_a_flipped_meaning_the_model_passed():
    back_translation = ORIGINAL.replace("It took", "It did not take")
    state = build_graph(DRAFT, "PASS", back_translation).invoke(
        {"topic": "x", "language": "French"}
    )
    assert state["back_translation"] == back_translation
    assert state["review_passed"] is False
    assert state["review_notes"] == [
        'Negations ("not", "never", "no" ...) in "It took 10,000 ms.": '
        "0 in the original, 1 in the back-translation."
    ]


def test_cli_prints_the_notes_and_still_writes_the_post(monkeypatch, capsys, tmp_path):
    graph = build_graph(DRAFT, "FAIL\n- The intro says the opposite.")
    monkeypatch.setattr(cli, "get_llm", lambda **kwargs: None)
    monkeypatch.setattr(cli, "get_review_llm", lambda **kwargs: None)
    monkeypatch.setattr(cli, "build_blog_graph", lambda llm, **kwargs: graph)
    out, back = tmp_path / "post.md", tmp_path / "post.en.md"

    cli.main(["x", "--language", "French", "-o", str(out), "--back-translation", str(back)])

    assert "- The intro says the opposite." in capsys.readouterr().err
    assert out.read_text(encoding="utf-8").startswith("# Tester des agents")
    assert back.read_text(encoding="utf-8") == ORIGINAL + "\n"
