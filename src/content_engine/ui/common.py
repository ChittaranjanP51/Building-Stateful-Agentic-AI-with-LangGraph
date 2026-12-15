"""Helpers shared by the Streamlit pages."""

import uuid
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import streamlit as st
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from content_engine.config import ProviderName, get_settings
from content_engine.llm import (
    PROVIDER_CONNECTION_ERRORS,
    PROVIDER_STATUS_ERRORS,
    PROVIDERS,
    MissingAPIKeyError,
    default_model,
    get_llm,
    missing_review_key_message,
    review_choice,
)


def init_session_state() -> None:
    """Per-browser-session state. The checkpointer is LangGraph's memory for this user."""
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = InMemorySaver()
    if "chat_thread_id" not in st.session_state:
        st.session_state.chat_thread_id = uuid.uuid4().hex
    if "agent_thread_id" not in st.session_state:
        st.session_state.agent_thread_id = uuid.uuid4().hex


def render_sidebar() -> None:
    settings = get_settings()
    with st.sidebar:
        provider: ProviderName = st.segmented_control(
            "LLM provider",
            list(PROVIDERS),
            format_func=lambda name: PROVIDERS[name].label,
            default=settings.provider,
            required=True,
            key="provider",
            persist_state="session",
        )
        info = PROVIDERS[provider]
        default = default_model(provider)
        models = [default, *(m for m in info.models if m != default)]
        st.selectbox(
            "Model",
            models,
            key=f"model_{provider}",
            persist_state="session",
            format_func=lambda model: f"{model} · {info.models.get(model, 'custom')}",
            accept_new_options=info.key_env is not None,
            help="Pick a model or type any model ID the provider serves.",
        )
        if info.key_env:
            has_env_key = bool(getattr(settings, info.key_env.lower()))
            st.text_input(
                f"{info.label} API key",
                type="password",
                key=f"api_key_{provider}",
                persist_state="session",
                placeholder=f"Using {info.key_env} from the server" if has_env_key else "",
                help=f"Kept only in this browser session. Get a key at {info.key_url}.",
            )
        else:
            st.caption(
                ":material/science: Demo mode: scripted model replies. Graphs, memory, "
                "tools and code execution are real."
            )
        if settings.langsmith_tracing:
            st.caption(
                f":material/monitoring: LangSmith tracing on · `{settings.langsmith_project}`"
            )
        else:
            st.caption(":material/monitoring: LangSmith tracing off (set `LANGSMITH_TRACING=true`)")


@st.cache_resource(max_entries=16, show_spinner=False)
def _cached_llm(
    provider: ProviderName, model: str, temperature: float | None, api_key: str | None
) -> BaseChatModel:
    return get_llm(provider=provider, model=model, temperature=temperature, api_key=api_key)


def require_llm(temperature: float | None = None) -> BaseChatModel:
    """Return this session's LLM, or explain how to add a key and stop the page."""
    provider: ProviderName = st.session_state.get("provider") or get_settings().provider
    try:
        return _cached_llm(
            provider,
            st.session_state.get(f"model_{provider}") or default_model(provider),
            temperature,
            st.session_state.get(f"api_key_{provider}") or None,
        )
    except MissingAPIKeyError:
        info = PROVIDERS[provider]
        st.info(
            f"Paste a {info.label} API key in the sidebar, or set `{info.key_env}` in `.env` "
            f"and restart the app. Get a key at [{info.key_url}]({info.key_url}). "
            "To look around without a key, choose **Demo** in the sidebar.",
            title=f"Add a {info.label} API key to start",
            icon=":material/key:",
        )
        st.stop()


def require_review_llm() -> BaseChatModel:
    """Return the model that back-translates and reviews translations, at temperature 0.

    Call it after ``require_llm``. It is this session's model unless REVIEW_PROVIDER or
    REVIEW_MODEL picks another one; a missing key for that one stops the page.
    """
    provider: ProviderName = st.session_state.get("provider") or get_settings().provider
    review_provider, review_model, api_key = review_choice(
        provider,
        st.session_state.get(f"model_{provider}") or default_model(provider),
        st.session_state.get(f"api_key_{provider}") or None,
    )
    try:
        return _cached_llm(review_provider, review_model, 0, api_key)
    except MissingAPIKeyError:
        st.error(
            missing_review_key_message(review_provider),
            title="Add a key for the translation reviewer",
            icon=":material/key:",
        )
        st.stop()


@dataclass
class Outcome:
    ok: bool = True


@contextmanager
def show_llm_errors() -> Generator[Outcome]:
    """Turn LLM provider failures into on-page errors instead of a stack trace.

    The yielded ``Outcome`` tells the caller whether the block succeeded, e.g. to
    skip an ``st.rerun()`` that would wipe the error off the page.
    """
    outcome = Outcome()
    try:
        yield outcome
    except PROVIDER_STATUS_ERRORS as exc:
        outcome.ok = False
        status = getattr(exc, "status_code", "?")
        message = getattr(exc, "message", str(exc))
        st.error(message, title=f"LLM provider error ({status})", icon=":material/error:")
    except PROVIDER_CONNECTION_ERRORS:
        outcome.ok = False
        st.error(
            "Could not reach the LLM provider. Check your connection and try again.",
            title="Connection failed",
            icon=":material/wifi_off:",
        )


def stream_reply(
    graph: CompiledStateGraph, prompt: str, config: RunnableConfig, node: str
) -> Iterator[str]:
    """Yield the tokens one node generates, for ``st.write_stream``."""
    for chunk, metadata in graph.stream(
        {"messages": [HumanMessage(prompt)]}, config, stream_mode="messages"
    ):
        is_token = metadata.get("langgraph_node") == node and isinstance(chunk, AIMessageChunk)
        if is_token and chunk.text:
            yield chunk.text
