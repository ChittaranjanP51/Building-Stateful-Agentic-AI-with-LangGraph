import pytest

from content_engine.graphs import build_blog_graph
from content_engine.graphs.blog.nodes import (
    clean_title,
    needs_translation,
    route_after_content,
    strip_leading_h1,
)
from tests.fakes import FunctionChatModel, last_text


def blog_responder(messages):
    prompt = last_text(messages)
    if prompt.startswith("Brainstorm"):
        return '"Title: Stateful Agents 101"'
    if prompt.startswith("Write a blog post"):
        return "# Stateful Agents 101\n\nIntro paragraph.\n\n## Section\nBody."
    if prompt.startswith("Back-translate"):
        return prompt.split("\n\n", 1)[1].replace("[FR] ", "")
    if prompt.startswith("Translate"):
        text = prompt.split("\n\n", 1)[1]
        return f"[FR] {text}"
    if prompt.startswith("Compare"):
        return "PASS"
    raise AssertionError(f"unexpected prompt: {prompt[:60]}")


@pytest.fixture
def llm():
    return FunctionChatModel(responder=blog_responder, calls=[])


def test_english_skips_translation(llm):
    state = build_blog_graph(llm).invoke({"topic": "LangGraph", "language": "English"})

    assert state["title"] == "Stateful Agents 101"
    assert state["translated"] is False
    assert state["content"].startswith("Intro paragraph.")  # repeated H1 removed
    assert state["final_content"].startswith("# Stateful Agents 101\n\nIntro paragraph.")
    assert len(llm.calls) == 2
    assert "review_passed" not in state  # nothing was translated, so nothing to review


def test_other_language_routes_through_translation(llm):
    state = build_blog_graph(llm).invoke({"topic": "LangGraph", "language": "French"})

    assert state["translated"] is True
    assert state["title"] == "[FR] Stateful Agents 101"
    assert state["content"].startswith("[FR] Intro paragraph.")
    assert state["final_content"].startswith("# [FR] Stateful Agents 101")
    assert state["original_title"] == "Stateful Agents 101"
    assert state["original_content"].startswith("Intro paragraph.")
    assert state["back_translation"].startswith("# Stateful Agents 101\n\nIntro paragraph.")
    assert state["review_passed"] is True
    assert state["review_notes"] == []
    assert len(llm.calls) == 6


def test_a_separate_model_back_translates_and_reviews(llm):
    reviewer = FunctionChatModel(responder=blog_responder, calls=[])
    graph = build_blog_graph(llm, review_llm=reviewer)
    state = graph.invoke({"topic": "LangGraph", "language": "French"})

    assert state["review_passed"] is True
    assert [last_text(call).split()[0] for call in reviewer.calls] == ["Back-translate", "Compare"]
    assert len(llm.calls) == 4  # title, body, and the translations of both


def test_transcript_is_sent_to_the_agents(llm):
    build_blog_graph(llm).invoke({"transcript": "Today we talk about checkpointers."})

    assert all("checkpointers" in last_text(call) for call in llm.calls)


def test_stream_reports_each_node(llm):
    graph = build_blog_graph(llm)
    nodes = [
        node
        for update in graph.stream({"topic": "x", "language": "Hindi"}, stream_mode="updates")
        for node in update
    ]
    assert nodes == [
        "title_agent",
        "content_agent",
        "translation_agent",
        "back_translator",
        "translation_reviewer",
        "finalize",
    ]


@pytest.mark.parametrize(
    ("language", "expected"),
    [("English", False), (" en ", False), ("", False), (None, False), ("Hindi", True)],
)
def test_needs_translation(language, expected):
    assert needs_translation(language) is expected
    assert route_after_content({"language": language}) == (
        "translation_agent" if expected else "finalize"
    )


def test_clean_title_and_strip_h1():
    assert clean_title('\n## "My Title"\nextra') == "My Title"
    assert clean_title("Title: **Bold**") == "Bold"
    assert strip_leading_h1("# Heading\n\nBody") == "Body"
    assert strip_leading_h1("## Section\nBody") == "## Section\nBody"
