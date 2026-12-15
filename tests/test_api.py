import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from content_engine.api import dependencies
from content_engine.api.main import create_app
from content_engine.config import Settings
from content_engine.graphs import (
    build_blog_graph,
    build_chatbot_graph,
    build_coding_graph,
    build_tool_agent_graph,
)
from tests.fakes import FunctionChatModel
from tests.test_blog_graph import blog_responder


@pytest.fixture
def client():
    app = create_app()

    def tool_responder(messages):
        if isinstance(messages[-1], ToolMessage):
            return "It is 42."
        return AIMessage(
            content="",
            tool_calls=[{"name": "calculator", "args": {"expression": "6*7"}, "id": "c1"}],
        )

    fake = lambda responder: FunctionChatModel(responder=responder, calls=[])  # noqa: E731
    blog = build_blog_graph(fake(blog_responder))
    chat = build_chatbot_graph(fake(lambda m: f"{len(m) - 1} messages so far"))
    agent = build_tool_agent_graph(fake(tool_responder))
    code = build_coding_graph(fake(lambda m: "```python\nprint('hello')\n```"))

    app.dependency_overrides = {
        dependencies.get_blog_graph: lambda: blog,
        dependencies.get_chatbot_graph: lambda: chat,
        dependencies.get_tool_agent_graph: lambda: agent,
        dependencies.get_coding_graph: lambda: code,
    }
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["review_provider"] and body["review_model"]


def test_generate_blog(client):
    response = client.post("/generate_blog", json={"topic": "LangGraph", "language": "French"})
    assert response.status_code == 200
    body = response.json()
    assert body["translated"] is True
    assert body["final_content"].startswith("# [FR] Stateful Agents 101")
    assert body["original_title"] == "Stateful Agents 101"
    assert body["back_translation"].startswith("# Stateful Agents 101")
    assert body["review_passed"] is True
    assert body["review_notes"] == []


def test_english_blog_has_no_review(client):
    body = client.post("/generate_blog", json={"topic": "LangGraph"}).json()
    assert body["translated"] is False
    assert body["review_passed"] is None
    assert body["original_content"] is None
    assert body["back_translation"] is None


def test_generate_blog_requires_topic_or_transcript(client):
    response = client.post("/generate_blog", json={"topic": "  "})
    assert response.status_code == 422


def test_chat_keeps_memory_per_thread(client):
    first = client.post("/chat", json={"message": "hi"}).json()
    second = client.post("/chat", json={"message": "again", "thread_id": first["thread_id"]}).json()

    assert first["reply"] == "1 messages so far"
    assert second["reply"] == "3 messages so far"
    assert second["thread_id"] == first["thread_id"]


def test_agent_reports_tool_calls(client):
    body = client.post("/agent", json={"message": "6 times 7?"}).json()
    assert body["reply"] == "It is 42."
    assert body["tool_calls"] == [{"name": "calculator", "args": {"expression": "6*7"}}]


def test_generate_code(client):
    body = client.post("/generate_code", json={"task": "say hello"}).json()
    assert body["success"] is True
    assert body["stdout"].strip() == "hello"
    assert body["attempts"] == 1


def test_missing_api_key_returns_503(monkeypatch):
    monkeypatch.setattr(
        "content_engine.llm.get_settings",
        lambda: Settings(
            _env_file=None, llm_provider="groq", groq_api_key=None, openai_api_key=None
        ),
    )
    dependencies.get_blog_graph.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/generate_blog", json={"topic": "x"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_missing_reviewer_key_returns_503(monkeypatch):
    monkeypatch.setattr(
        "content_engine.llm.get_settings",
        lambda: Settings(
            _env_file=None, llm_provider="demo", review_provider="openai", openai_api_key=None
        ),
    )
    dependencies.get_blog_graph.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/generate_blog", json={"topic": "x"})
    dependencies.get_blog_graph.cache_clear()
    assert response.status_code == 503
    assert "REVIEW_PROVIDER" in response.json()["detail"]
    assert "OPENAI_API_KEY" in response.json()["detail"]
