import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from content_engine import llm
from content_engine.config import Settings
from content_engine.demo_llm import DemoChatModel
from content_engine.graphs import (
    build_blog_graph,
    build_chatbot_graph,
    build_coding_graph,
    build_tool_agent_graph,
)


def settings(**values) -> Settings:
    base = {"groq_api_key": None, "openai_api_key": None, "llm_provider": "auto"}
    return Settings(_env_file=None, **(base | values))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, "groq"),
        ({"openai_api_key": "sk-x"}, "openai"),
        ({"groq_api_key": "gsk-x", "openai_api_key": "sk-x"}, "groq"),
        ({"groq_api_key": "gsk-x", "llm_provider": "openai"}, "openai"),
        ({"llm_provider": "demo"}, "demo"),
    ],
)
def test_provider_resolution(values, expected):
    assert settings(**values).provider == expected


def test_get_llm_builds_each_provider(monkeypatch):
    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: settings(
            groq_api_key="gsk-x",
            openai_api_key="sk-x",
            openai_base_url="http://localhost:11434/v1",
        ),
    )
    assert isinstance(llm.get_llm("groq"), ChatGroq)
    openai_model = llm.get_llm("openai", model="llama3.1")
    assert isinstance(openai_model, ChatOpenAI)
    assert openai_model.model_name == "llama3.1"
    assert str(openai_model.openai_api_base).startswith("http://localhost:11434")
    assert isinstance(llm.get_llm("demo"), DemoChatModel)


def test_missing_key_names_the_right_variable(monkeypatch):
    monkeypatch.setattr(llm, "get_settings", lambda: settings())
    with pytest.raises(llm.MissingAPIKeyError, match="OPENAI_API_KEY"):
        llm.get_llm("openai")
    with pytest.raises(llm.MissingAPIKeyError, match="GROQ_API_KEY"):
        llm.get_llm("groq")


# --- The translation reviewer's model ---------------------------------------
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, ("groq", "writer-model", "key")),  # the writer reviews its own work
        ({"review_model": "big"}, ("groq", "big", "key")),
        ({"review_provider": "groq"}, ("groq", "writer-model", "key")),
        ({"review_provider": "openai"}, ("openai", "gpt-5.4-mini", None)),
        (
            {"review_provider": "openai", "review_model": "gpt-5.6-terra"},
            ("openai", "gpt-5.6-terra", None),
        ),
        ({"review_provider": "", "review_model": ""}, ("groq", "writer-model", "key")),
    ],
)
def test_review_choice(monkeypatch, values, expected):
    monkeypatch.setattr(llm, "get_settings", lambda: settings(**values))
    assert llm.review_choice("groq", "writer-model", "key") == expected


def test_review_model_runs_at_temperature_zero(monkeypatch):
    monkeypatch.setattr(llm, "get_settings", lambda: settings(groq_api_key="gsk-x"))
    reviewer = llm.get_review_llm("groq")
    assert isinstance(reviewer, ChatGroq)
    assert reviewer.temperature < 1e-6  # ChatGroq sends 0 as 1e-8, the lowest Groq accepts


def test_missing_reviewer_key_names_the_setting(monkeypatch):
    monkeypatch.setattr(llm, "get_settings", lambda: settings(review_provider="openai"))
    with pytest.raises(llm.MissingAPIKeyError, match="REVIEW_PROVIDER.*OPENAI_API_KEY"):
        llm.get_review_llm("demo")


# --- The offline demo model drives every graph end to end --------------------
@pytest.fixture
def demo():
    return DemoChatModel(latency=0, token_delay=0)


def test_demo_blog_in_french(demo):
    state = build_blog_graph(demo).invoke(
        {"topic": "Building stateful AI agents with LangGraph", "language": "French"}
    )
    assert state["translated"] is True
    assert state["title"].startswith("Créer des agents IA avec état")
    assert "## Modéliser l'agent comme un graphe" in state["final_content"]
    assert state["back_translation"].startswith(
        "# Building Stateful AI Agents with LangGraph: From Prototype to Production"
    )
    assert "a checkpointer, not a prompt" in state["back_translation"]
    assert state["review_passed"] is True


def test_demo_says_when_it_cannot_translate(demo):
    state = build_blog_graph(demo).invoke({"topic": "AI agents", "language": "Hindi"})
    assert state["review_passed"] is False
    assert "only translates into French" in state["review_notes"][0]


def test_demo_chat_uses_memory(demo):
    graph = build_chatbot_graph(demo)
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke(
        {"messages": [HumanMessage("I'm writing for beginner Python developers. Suggest ideas.")]},
        config,
    )
    reply = graph.invoke({"messages": [HumanMessage("Which one fits best?")]}, config)
    assert "beginner Python developers" in reply["messages"][-1].text


def test_demo_research_agent_calls_real_calculator(demo):
    state = build_tool_agent_graph(demo).invoke(
        {
            "messages": [
                HumanMessage("A 1,800-word post at 238 words per minute: how many minutes?")
            ]
        },
        {"configurable": {"thread_id": "t"}},
    )
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tool_message.text.startswith("7.56")
    assert "7.6 minutes" in state["messages"][-1].text


def test_demo_coding_agent_fixes_and_runs(demo):
    state = build_coding_graph(demo).invoke(
        {"task": "Find the 10 most common words in a paragraph and print them"}
    )
    assert [attempt["success"] for attempt in state["history"]] == [False, True]
    assert "NameError" in state["history"][0]["stderr"]
    assert state["stdout"].splitlines()[0].startswith("langgraph")
