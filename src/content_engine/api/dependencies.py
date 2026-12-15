"""Graph providers for FastAPI dependency injection.

Each graph is compiled once per process on first use (``lru_cache``), so the
chat graphs keep one shared checkpointer and conversations survive between
requests. Tests swap these out with ``app.dependency_overrides``.
"""

from functools import lru_cache

from langgraph.graph.state import CompiledStateGraph

from content_engine.config import get_settings
from content_engine.graphs import (
    build_blog_graph,
    build_chatbot_graph,
    build_coding_graph,
    build_tool_agent_graph,
)
from content_engine.llm import get_llm, get_review_llm


@lru_cache
def get_blog_graph() -> CompiledStateGraph:
    return build_blog_graph(get_llm(), review_llm=get_review_llm())


@lru_cache
def get_chatbot_graph() -> CompiledStateGraph:
    return build_chatbot_graph(get_llm(), history_window=get_settings().chat_history_window)


@lru_cache
def get_tool_agent_graph() -> CompiledStateGraph:
    return build_tool_agent_graph(get_llm(temperature=0))


@lru_cache
def get_coding_graph() -> CompiledStateGraph:
    settings = get_settings()
    return build_coding_graph(
        get_llm(temperature=0),
        max_attempts=settings.code_max_attempts,
        timeout_seconds=settings.code_exec_timeout_seconds,
        execution_enabled=settings.code_execution_enabled,
    )
