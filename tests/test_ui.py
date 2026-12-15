"""Headless tests of the Streamlit pages, with the Groq model swapped for a fake."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

from tests.fakes import FunctionChatModel
from tests.test_blog_graph import blog_responder

TIMEOUT = 30
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def ui_responder(messages):
    prompt = messages[-1]
    if isinstance(prompt, ToolMessage):
        return f"The result is {prompt.text}."
    text = prompt.text
    if text.startswith(
        ("Brainstorm", "Write a blog post", "Translate", "Back-translate", "Compare")
    ):
        return blog_responder(messages)
    if text.startswith("Task:"):
        return "```python\nprint(sum(range(10)))\n```"
    if "times" in text:
        return AIMessage(
            content="",
            tool_calls=[{"name": "calculator", "args": {"expression": "6*7"}, "id": "c1"}],
        )
    humans = sum(isinstance(m, HumanMessage) for m in messages)
    return f"Reply number {humans}"


@pytest.fixture
def app(monkeypatch):
    fake = FunctionChatModel(responder=ui_responder, calls=[])
    monkeypatch.setattr("content_engine.ui.common._cached_llm", lambda *args: fake)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def test_blog_page_generates_and_translates(app):
    app.text_input(key="blog_topic").set_value("LangGraph")
    app.selectbox(key="blog_language").set_value("French")
    app.button[0].click().run()

    assert not app.exception
    step_labels = [s.label for s in app.status]
    assert "Translation agent" in step_labels
    assert "Back-translation into English" in step_labels
    assert "Translation reviewer" in step_labels
    assert "Post ready" in step_labels
    assert not app.warning
    assert [tab.label.rsplit(": ", 1)[-1] for tab in app.tabs] == [
        "French post",
        "Compare in English",
    ]
    bodies = [m.value for m in app.markdown]
    assert "**English draft**" in bodies
    assert "**Back-translation from French**" in bodies
    # Side by side: the draft and the back-translation, with headings two levels smaller.
    assert bodies.count("### Stateful Agents 101\n\nIntro paragraph.\n\n#### Section\nBody.") == 2
    assert any("# [FR] Stateful Agents 101" in m.value for m in app.markdown)
    assert app.download_button  # Markdown export is offered


def test_blog_page_warns_when_the_review_fails(app, monkeypatch):
    def responder(messages):
        if messages[-1].text.startswith("Compare"):
            return 'FAIL\n- "$5" became "$50".'
        return ui_responder(messages)

    fake = FunctionChatModel(responder=responder, calls=[])
    monkeypatch.setattr("content_engine.ui.common._cached_llm", lambda *args: fake)
    app.text_input(key="blog_topic").set_value("LangGraph")
    app.selectbox(key="blog_language").set_value("French")
    app.button[0].click().run()

    assert not app.exception
    assert "Needs review" in [s.label for s in app.status]
    assert [w.value for w in app.warning] == [r'- "\$5" became "\$50".']


def test_chat_page_remembers_the_thread(app):
    app.switch_page("app_pages/chat.py").run()
    app.chat_input[0].set_value("hello").run()
    app.chat_input[0].set_value("again").run()

    assert not app.exception
    bodies = [m.value for m in app.markdown]
    assert "Reply number 1" in bodies
    assert "Reply number 2" in bodies  # the model saw both user turns
    assert any("4 messages" in c.value for c in app.caption)


def test_research_page_shows_tool_steps(app):
    app.switch_page("app_pages/research_agent.py").run()
    app.chat_input[0].set_value("What is 6 times 7?").run()

    assert not app.exception
    assert any(s.label.startswith("Calculated") for s in app.status)
    assert "The result is 42." in [m.value for m in app.markdown]


def test_coding_page_runs_generated_code(app):
    app.switch_page("app_pages/coding_agent.py").run()
    app.text_area(key="code_task").set_value("sum 0..9")
    app.button[0].click().run()

    assert not app.exception
    assert app.success
    assert any(c.value.strip() == "45" for c in app.code)
